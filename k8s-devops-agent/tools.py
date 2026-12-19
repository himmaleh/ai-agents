import functools
import json
import os
from collections import Counter
from datetime import datetime, timezone

import yaml
from kubernetes import client, utils
from kubernetes.client.rest import ApiException
from langchain_core.tools import tool

from k8s_client import api_client, apps, core, custom

from dotenv import load_dotenv

load_dotenv()

PROTECTED_NAMESPACES = {n.strip() for n in os.getenv("PROTECTED_NAMESPACES", "kube-system").split(",") if n.strip()}
WRITE_TOOL_NAMES = {"create_namespace", "create_pod", "create_deployment", "create_service",
                    "create_from_yaml", "scale_deployment", "restart_deployment", "delete_resource"}
SEARCH_TOOL_NAMES = {"web_search", "search_k8s_docs", "read_webpage"}

ALL_WORDS = {"all", "*", "any", "all-namespaces", "--all-namespaces", "-a"}


# ======================================================================
# helpers
# ======================================================================
def _api_msg(e: ApiException) -> str:
    try:
        return json.loads(e.body).get("message", e.body)
    except Exception:
        return str(e.body)


def safe(fn):
    """Return errors as text so the LLM can reason about them instead of crashing."""
    @functools.wraps(fn)
    def wrapper(*a, **k):
        try:
            return fn(*a, **k)
        except ApiException as e:
            return f"Kubernetes API error {e.status} ({e.reason}): {_api_msg(e)}"
        except Exception as e:
            return f"Error in {fn.__name__}: {type(e).__name__}: {e}"
    return wrapper


def _guard():
    if os.getenv("READ_ONLY", "false").lower() == "true":
        return "READ_ONLY mode is on. Write operations are disabled."
    return None

def _protected(ns):
    if ns and ns in PROTECTED_NAMESPACES:
        return (f"POLICY_BLOCKED: this agent may not create, change or delete anything in namespace '{ns}'. "
                "Do not retry or look for a workaround. Tell the user it is blocked by policy.")
    return None

def _age(ts):
    if not ts:
        return "?"
    s = int((datetime.now(timezone.utc) - ts).total_seconds())
    for unit, n in (("d", 86400), ("h", 3600), ("m", 60)):
        if s >= n:
            return f"{s // n}{unit}"
    return f"{s}s"


def _pod_status(p):
    cs_all = (p.status.init_container_statuses or []) + (p.status.container_statuses or [])
    for cs in cs_all:
        st = cs.state
        if st and st.waiting and st.waiting.reason:
            return st.waiting.reason
        if st and st.terminated and st.terminated.reason not in (None, "Completed"):
            return st.terminated.reason
    return p.status.phase


def _ev_time(e):
    return (e.last_timestamp or e.event_time or e.metadata.creation_timestamp
            or datetime.min.replace(tzinfo=timezone.utc))


def _tail(text: str, limit: int = 6000) -> str:
    return text if len(text) <= limit else "...(truncated)...\n" + text[-limit:]


def _cap(rows, limit=150):
    if len(rows) > limit:
        return rows[:limit] + [f"... {len(rows) - limit} more rows not shown. Narrow with namespace or label_selector."]
    return rows


def _scope(namespace: str, all_namespaces: bool = False):
    """None = all namespaces, otherwise the namespace name. Empty namespace means all."""
    if all_namespaces or not namespace or namespace.lower() in ALL_WORDS:
        return None
    return namespace


def _pods(ns, **kw):
    api = core()
    return (api.list_pod_for_all_namespaces(**kw) if ns is None else api.list_namespaced_pod(ns, **kw)).items


def _deployments(ns, **kw):
    api = apps()
    return (api.list_deployment_for_all_namespaces(**kw) if ns is None
            else api.list_namespaced_deployment(ns, **kw)).items


def _services(ns, **kw):
    api = core()
    return (api.list_service_for_all_namespaces(**kw) if ns is None else api.list_namespaced_service(ns, **kw)).items


def _events_list(ns, **kw):
    api = core()
    return (api.list_event_for_all_namespaces(**kw) if ns is None else api.list_namespaced_event(ns, **kw)).items


def _pvcs(ns, **kw):
    api = core()
    return (api.list_persistent_volume_claim_for_all_namespaces(**kw) if ns is None
            else api.list_namespaced_persistent_volume_claim(ns, **kw)).items


def _resolve(kind: str, name: str, namespace: str):
    """Find the namespace of a named object. Returns (namespace, None) or (None, message)."""
    if namespace and namespace.lower() not in ALL_WORDS:
        return namespace, None
    fs = f"metadata.name={name}"
    if kind == "pod":
        found = _pods(None, field_selector=fs)
    elif kind == "deployment":
        found = _deployments(None, field_selector=fs)
    else:
        found = _services(None, field_selector=fs)
    spaces = [i.metadata.namespace for i in found]
    if len(spaces) == 1:
        return spaces[0], None
    if not spaces:
        return None, f"No {kind} named '{name}' found in any namespace."
    return None, f"Multiple {kind}s named '{name}' exist in namespaces {spaces}. Ask the user which namespace."


# ======================================================================
# READ tools
# ======================================================================
@tool
@safe
def list_namespaces() -> str:
    """List all namespaces in the cluster with their status."""
    items = core().list_namespace().items
    return "\n".join(f"{n.metadata.name}\t{n.status.phase}\t{_age(n.metadata.creation_timestamp)}" for n in items)


@tool
@safe
def list_pods(namespace: str = "", label_selector: str = "", all_namespaces: bool = False) -> str:
    """List pods with status, ready containers, restarts, node and age. Leave namespace EMPTY to list pods in ALL namespaces; set namespace only if the user names one."""
    pods = _pods(_scope(namespace, all_namespaces), label_selector=label_selector or None)
    if not pods:
        return "No pods found."
    rows = ["NAMESPACE\tNAME\tREADY\tSTATUS\tRESTARTS\tNODE\tAGE"]
    for p in pods:
        cs = p.status.container_statuses or []
        ready = f"{sum(1 for c in cs if c.ready)}/{len(p.spec.containers)}"
        restarts = sum(c.restart_count for c in cs)
        rows.append(f"{p.metadata.namespace}\t{p.metadata.name}\t{ready}\t{_pod_status(p)}\t{restarts}\t"
                    f"{p.spec.node_name or '-'}\t{_age(p.metadata.creation_timestamp)}")
    return "\n".join(_cap(rows))


@tool
@safe
def get_pod_details(name: str, namespace: str = "") -> str:
    """Describe a pod: node, IP, containers, images, resources, state, last state, restarts and conditions. Namespace optional; it is found automatically if empty."""
    ns, err = _resolve("pod", name, namespace)
    if err:
        return err
    p = core().read_namespaced_pod(name, ns)
    out = [f"Pod {ns}/{name}  phase={p.status.phase}  node={p.spec.node_name}  ip={p.status.pod_ip}",
           f"labels={p.metadata.labels}"]
    for c in p.spec.containers:
        res = c.resources.to_dict() if c.resources else {}
        out.append(f"container {c.name}: image={c.image} resources={res}")
    for cs in p.status.container_statuses or []:
        out.append(f"status {cs.name}: ready={cs.ready} restarts={cs.restart_count} "
                   f"state={cs.state.to_dict() if cs.state else None} "
                   f"last_state={cs.last_state.to_dict() if cs.last_state else None}")
    for cond in p.status.conditions or []:
        out.append(f"condition {cond.type}={cond.status} {cond.reason or ''} {cond.message or ''}")
    return "\n".join(out)


@tool
@safe
def get_pod_logs(pod_name: str, namespace: str = "", container: str = "",
                 tail_lines: int = 100, previous: bool = False) -> str:
    """Get logs of a pod. Namespace optional; found automatically if empty. Set previous=true for logs of the last crashed container. Specify container for multi-container pods."""
    ns, err = _resolve("pod", pod_name, namespace)
    if err:
        return err
    logs = core().read_namespaced_pod_log(pod_name, ns, container=container or None,
                                          tail_lines=tail_lines, previous=previous)
    return _tail(logs) or "(no logs)"


@tool
@safe
def get_events(namespace: str = "", involved_object: str = "", warnings_only: bool = False,
               all_namespaces: bool = False) -> str:
    """List recent events. Leave namespace EMPTY for ALL namespaces. Optionally filter by object name (pod/deployment). warnings_only=true shows only Warning events."""
    fs = f"involvedObject.name={involved_object}" if involved_object else None
    evs = _events_list(_scope(namespace, all_namespaces), field_selector=fs)
    if warnings_only:
        evs = [e for e in evs if e.type == "Warning"]
    evs.sort(key=_ev_time)
    if not evs:
        return "No events found."
    return "\n".join(f"{e.metadata.namespace}\t{e.type}\t{e.reason}\t{e.involved_object.kind}/{e.involved_object.name}\t"
                     f"{e.message}\t(x{e.count or 1})" for e in evs[-30:])


@tool
@safe
def list_deployments(namespace: str = "", all_namespaces: bool = False) -> str:
    """List deployments with ready/desired replicas and images. Leave namespace EMPTY for ALL namespaces."""
    items = _deployments(_scope(namespace, all_namespaces))
    if not items:
        return "No deployments found."
    rows = [f"{d.metadata.namespace}\t{d.metadata.name}\tready={d.status.ready_replicas or 0}/{d.spec.replicas}\t"
            f"images={[c.image for c in d.spec.template.spec.containers]}" for d in items]
    return "\n".join(_cap(rows))


@tool
@safe
def get_rollout_status(name: str, namespace: str = "") -> str:
    """Show rollout health of a deployment: replicas, updated, available, unavailable and conditions. Namespace optional; found automatically if empty."""
    ns, err = _resolve("deployment", name, namespace)
    if err:
        return err
    d = apps().read_namespaced_deployment(name, ns)
    s = d.status
    out = [f"{ns}/{name}: desired={d.spec.replicas} updated={s.updated_replicas or 0} ready={s.ready_replicas or 0} "
           f"available={s.available_replicas or 0} unavailable={s.unavailable_replicas or 0}"]
    for c in s.conditions or []:
        out.append(f"{c.type}={c.status} {c.reason}: {c.message}")
    return "\n".join(out)


@tool
@safe
def list_services(namespace: str = "", all_namespaces: bool = False) -> str:
    """List services with type, cluster IP and ports. Leave namespace EMPTY for ALL namespaces. Services have no running/stopped state; to find broken services use find_broken_services."""
    items = _services(_scope(namespace, all_namespaces))
    if not items:
        return "No services found."
    rows = [f"{s.metadata.namespace}\t{s.metadata.name}\t{s.spec.type}\t{s.spec.cluster_ip}\t"
            f"{[f'{p.port}->{p.target_port}/{p.protocol}' for p in s.spec.ports or []]}" for s in items]
    return "\n".join(_cap(rows))


@tool
@safe
def check_service_endpoints(name: str, namespace: str = "") -> str:
    """Debug one service: selector, ready/not-ready endpoints and matching pods. Use when a service is unreachable. Namespace optional; found automatically if empty."""
    ns, err = _resolve("service", name, namespace)
    if err:
        return err
    svc = core().read_namespaced_service(name, ns)
    sel = svc.spec.selector or {}
    sel_str = ",".join(f"{k}={v}" for k, v in sel.items())
    ep = core().read_namespaced_endpoints(name, ns)
    ready, notready = [], []
    for sub in ep.subsets or []:
        ready += [a.ip for a in sub.addresses or []]
        notready += [a.ip for a in sub.not_ready_addresses or []]
    pods = core().list_namespaced_pod(ns, label_selector=sel_str).items if sel_str else []
    out = [f"Service {ns}/{name} selector={sel_str or 'NONE'}",
           f"ready endpoints={ready} not-ready={notready}",
           f"pods matching selector: {[p.metadata.name for p in pods]}"]
    if not ready:
        out.append("HINT: no ready endpoints. Either the selector matches no pods (label mismatch), "
                   "or matching pods are not Ready (failing readiness probe / crashing).")
    return "\n".join(out)


@tool
@safe
def list_nodes() -> str:
    """List nodes with roles, Ready status, kubelet version and any pressure conditions."""
    rows = []
    for n in core().list_node().items:
        roles = [k.split("/")[1] for k in (n.metadata.labels or {}) if k.startswith("node-role.kubernetes.io/")]
        conds = {c.type: c.status for c in n.status.conditions}
        bad = [t for t, v in conds.items() if t != "Ready" and v == "True"]
        rows.append(f"{n.metadata.name}\tReady={conds.get('Ready')}\troles={roles or ['worker']}\t"
                    f"{n.status.node_info.kubelet_version}\tproblems={bad or 'none'}")
    return "\n".join(rows)


@tool
@safe
def top_pods(namespace: str = "", all_namespaces: bool = False) -> str:
    """Show current CPU and memory usage of pods (needs metrics-server; k3s ships it by default). Leave namespace EMPTY for ALL namespaces."""
    ns = _scope(namespace, all_namespaces)
    try:
        if ns is None:
            data = custom().list_cluster_custom_object("metrics.k8s.io", "v1beta1", "pods")
        else:
            data = custom().list_namespaced_custom_object("metrics.k8s.io", "v1beta1", ns, "pods")
    except ApiException as e:
        if e.status == 404:
            return "metrics-server is not installed or not ready, so usage metrics are unavailable."
        raise
    rows = []
    for item in data.get("items", []):
        for c in item["containers"]:
            rows.append(f"{item['metadata']['namespace']}\t{item['metadata']['name']}/{c['name']}\t"
                        f"cpu={c['usage']['cpu']}\tmem={c['usage']['memory']}")
    return "\n".join(_cap(rows)) or "No metrics found."


@tool
@safe
def list_pvcs(namespace: str = "", all_namespaces: bool = False) -> str:
    """List PersistentVolumeClaims with status, capacity and storage class. Leave namespace EMPTY for ALL namespaces."""
    items = _pvcs(_scope(namespace, all_namespaces))
    if not items:
        return "No PVCs found."
    rows = [f"{p.metadata.namespace}\t{p.metadata.name}\t{p.status.phase}\t"
            f"{(p.status.capacity or {}).get('storage', '-')}\t{p.spec.storage_class_name}" for p in items]
    return "\n".join(_cap(rows))


@tool
@safe
def cluster_summary() -> str:
    """Exact counts for the whole cluster: nodes, namespaces, deployments, services, and pods per namespace and per status. Use this for any 'how many' question."""
    pods = core().list_pod_for_all_namespaces().items
    by_ns = Counter(p.metadata.namespace for p in pods)
    by_status = Counter(_pod_status(p) for p in pods)
    return (f"nodes={len(core().list_node().items)} namespaces={len(core().list_namespace().items)} "
            f"deployments={len(apps().list_deployment_for_all_namespaces().items)} "
            f"services={len(core().list_service_for_all_namespaces().items)}\n"
            f"total pods={len(pods)}\npods per namespace={dict(by_ns)}\npods per status={dict(by_status)}")


@tool
@safe
def find_unhealthy_pods(namespace: str = "", all_namespaces: bool = False) -> str:
    """List pods that are not healthy: status other than Running, or Running but not all containers Ready. Leave namespace EMPTY for ALL namespaces. Use for 'pods not running / failing / stopped'."""
    rows = []
    for p in _pods(_scope(namespace, all_namespaces)):
        cs = p.status.container_statuses or []
        ready = sum(1 for c in cs if c.ready)
        status = _pod_status(p)
        if status in ("Succeeded", "Completed"):
            continue
        if status != "Running" or ready < len(p.spec.containers):
            rows.append(f"{p.metadata.namespace}\t{p.metadata.name}\t{status}\t{ready}/{len(p.spec.containers)}\t"
                        f"restarts={sum(c.restart_count for c in cs)}")
    return "\n".join(_cap(rows)) or "All pods are healthy."


@tool
@safe
def find_broken_services(namespace: str = "", all_namespaces: bool = False) -> str:
    """Find services with NO ready endpoints (unreachable). Leave namespace EMPTY for ALL namespaces. Use for 'services that are down / not working'."""
    svcs = _services(_scope(namespace, all_namespaces))
    ready = {(e.metadata.namespace, e.metadata.name): sum(len(s.addresses or []) for s in e.subsets or [])
             for e in core().list_endpoints_for_all_namespaces().items}
    rows = [f"{s.metadata.namespace}\t{s.metadata.name}\tselector={s.spec.selector}" for s in svcs
            if s.spec.selector and ready.get((s.metadata.namespace, s.metadata.name), 0) == 0]
    return "\n".join(_cap(rows)) or "Every service with a selector has at least one ready endpoint."


# ======================================================================
# WRITE tools (creates default to the 'default' namespace)
# ======================================================================
@tool
@safe
def create_namespace(name: str) -> str:
    """Create a namespace."""
    if g := _guard():
        return g
    if m := _protected(name):
        return m
    core().create_namespace(client.V1Namespace(metadata=client.V1ObjectMeta(name=name)))
    return f"Namespace {name} created."


@tool
@safe
def create_pod(name: str, image: str, namespace: str = "default", container_port: int = 0) -> str:
    """Create a single pod from a container image. The pod gets the label app=<name>."""
    if g := _guard():
        return g
    if m := _protected(namespace):
        return m
    c = client.V1Container(name=name, image=image,
                           ports=[client.V1ContainerPort(container_port=container_port)] if container_port else None)
    pod = client.V1Pod(metadata=client.V1ObjectMeta(name=name, labels={"app": name}),
                       spec=client.V1PodSpec(containers=[c]))
    core().create_namespaced_pod(namespace, pod)
    return f"Pod {namespace}/{name} created with image {image}."


@tool
@safe
def create_deployment(name: str, image: str, replicas: int = 1, namespace: str = "default",
                      container_port: int = 0) -> str:
    """Create a deployment (label app=<name>) with the given image and replica count."""
    if g := _guard():
        return g
    if m := _protected(namespace):
        return m
    labels = {"app": name}
    c = client.V1Container(name=name, image=image,
                           ports=[client.V1ContainerPort(container_port=container_port)] if container_port else None)
    dep = client.V1Deployment(
        metadata=client.V1ObjectMeta(name=name, labels=labels),
        spec=client.V1DeploymentSpec(
            replicas=replicas,
            selector=client.V1LabelSelector(match_labels=labels),
            template=client.V1PodTemplateSpec(metadata=client.V1ObjectMeta(labels=labels),
                                              spec=client.V1PodSpec(containers=[c]))))
    apps().create_namespaced_deployment(namespace, dep)
    return f"Deployment {namespace}/{name} created: {replicas} replica(s) of {image}."


@tool
@safe
def create_service(name: str, port: int, target_port: int = 0, namespace: str = "default",
                   service_type: str = "ClusterIP", selector_app: str = "") -> str:
    """Create a service (ClusterIP, NodePort or LoadBalancer) selecting pods with label app=<selector_app or name>."""
    if g := _guard():
        return g
    if m := _protected(namespace):
        return m
    svc = client.V1Service(
        metadata=client.V1ObjectMeta(name=name),
        spec=client.V1ServiceSpec(type=service_type,
                                  selector={"app": selector_app or name},
                                  ports=[client.V1ServicePort(port=port, target_port=target_port or port)]))
    core().create_namespaced_service(namespace, svc)
    return f"Service {namespace}/{name} ({service_type}) created: {port} -> {target_port or port}."


@tool
@safe
def create_from_yaml(yaml_text: str, namespace: str = "default") -> str:
    """Create resources from a YAML manifest string (supports multiple documents). Creates only; fails if a resource exists."""
    if g := _guard():
        return g
    docs = [d for d in yaml.safe_load_all(yaml_text) if d]
    for d in docs:  # check ALL documents before creating anything
        meta = d.get("metadata") or {}
        target = meta.get("name") if d.get("kind") == "Namespace" else (meta.get("namespace") or namespace)
        if m := _protected(target):
            return m
    created = []
    for d in docs:
        utils.create_from_dict(api_client(), d, namespace=namespace)
        created.append(f"{d.get('kind')}/{d['metadata']['name']}")
    return f"Created: {created}"


@tool
@safe
def scale_deployment(name: str, replicas: int, namespace: str = "") -> str:
    """Scale a deployment to the given number of replicas. Namespace optional; found automatically if empty."""
    if g := _guard():
        return g
    ns, err = _resolve("deployment", name, namespace)
    if err:
        return err
    if m := _protected(ns):
        return m
    apps().patch_namespaced_deployment_scale(name, ns, {"spec": {"replicas": replicas}})
    return f"Deployment {ns}/{name} scaled to {replicas}."


@tool
@safe
def restart_deployment(name: str, namespace: str = "") -> str:
    """Rolling-restart a deployment (same as kubectl rollout restart). Namespace optional; found automatically if empty."""
    if g := _guard():
        return g
    ns, err = _resolve("deployment", name, namespace)
    if err:
        return err
    if m := _protected(ns):
        return m
    body = {"spec": {"template": {"metadata": {"annotations": {
        "kubectl.kubernetes.io/restartedAt": datetime.now(timezone.utc).isoformat()}}}}}
    apps().patch_namespaced_deployment(name, ns, body)
    return f"Rolling restart triggered for {ns}/{name}."


@tool
@safe
def delete_resource(kind: str, name: str, namespace: str = "", confirm: bool = False) -> str:
    """Delete a pod, deployment or service. DESTRUCTIVE: ask the user to confirm first, then call again with confirm=true. Namespace optional; found automatically if empty."""
    if g := _guard():
        return g
    k = kind.lower()
    if k not in ("pod", "deployment", "service"):
        return "Unsupported kind. Use pod, deployment or service."
    ns, err = _resolve(k, name, namespace)
    if err:
        return err
    if m := _protected(ns):
        return m
    if not confirm:
        return f"NOT deleted. Ask the user to confirm deleting {k} {ns}/{name}, then call again with confirm=true."
    if k == "pod":
        core().delete_namespaced_pod(name, ns)
    elif k == "deployment":
        apps().delete_namespaced_deployment(name, ns)
    else:
        core().delete_namespaced_service(name, ns)
    return f"{k} {ns}/{name} deleted."
# ======================================================================
# DIAGNOSIS
# ======================================================================
HINTS = {
    "ImagePullBackOff": "Image can't be pulled: check image name/tag spelling, that the tag exists, registry reachability, and imagePullSecrets for private registries.",
    "ErrImagePull": "Image pull failed: check image name/tag, registry access and imagePullSecrets.",
    "InvalidImageName": "The image reference is malformed.",
    "CrashLoopBackOff": "Container starts then exits repeatedly: read previous logs and the exit code; usually an app error, bad command/args, or missing config.",
    "OOMKilled": "Container exceeded its memory limit: raise resources.limits.memory or fix a memory leak.",
    "CreateContainerConfigError": "Pod references a missing/invalid ConfigMap, Secret or key.",
    "CreateContainerError": "Container could not be created: check command, volume mounts and security context.",
    "RunContainerError": "Runtime failed to start the container: check entrypoint/command and permissions.",
    "Evicted": "Pod was evicted, usually node pressure (disk/memory).",
}
EXIT_HINTS = {
    1: "Exit code 1: application error; read the logs.",
    126: "Exit code 126: command found but not executable (permissions).",
    127: "Exit code 127: command/entrypoint not found in the image.",
    137: "Exit code 137: SIGKILL, typically OOMKilled or a failed liveness probe kill.",
    139: "Exit code 139: segmentation fault in the app.",
    143: "Exit code 143: SIGTERM, graceful termination (normal on rollout/scale-down).",
}


@tool
@safe
def diagnose_pod(name: str, namespace: str = "") -> str:
    """Collect status, container states, exit codes, warning events and recent logs for a pod and apply heuristics for the likely root cause. Use this first when a pod is failing. Namespace optional; found automatically if empty."""
    ns, err = _resolve("pod", name, namespace)
    if err:
        return err
    p = core().read_namespaced_pod(name, ns)
    st = p.status
    out = [f"Pod {ns}/{name}: status={_pod_status(p)} phase={st.phase} node={p.spec.node_name or 'UNSCHEDULED'}"]
    findings, restarts = [], 0

    for cs in (st.init_container_statuses or []) + (st.container_statuses or []):
        restarts += cs.restart_count
        s, last = cs.state, cs.last_state
        out.append(f"- container {cs.name}: image={cs.image} ready={cs.ready} restarts={cs.restart_count}")
        if s and s.waiting:
            out.append(f"  waiting: {s.waiting.reason} {s.waiting.message or ''}")
            findings.append(HINTS.get(s.waiting.reason))
        term = (last.terminated if last else None) or (s.terminated if s else None)
        if term:
            out.append(f"  last terminated: reason={term.reason} exit_code={term.exit_code}")
            findings.append(HINTS.get(term.reason))
            findings.append(EXIT_HINTS.get(term.exit_code))
        if s and s.running and not cs.ready:
            findings.append("Container is running but not Ready: readiness probe is failing (wrong path/port, or app slow to start).")

    if st.phase == "Pending" and not p.spec.node_name:
        findings.append("Pod is Pending and unscheduled: see FailedScheduling events (insufficient CPU/memory, taints, nodeSelector/affinity, unbound PVC).")

    evs = core().list_namespaced_event(ns, field_selector=f"involvedObject.name={name}").items
    warn = sorted([e for e in evs if e.type == "Warning"], key=_ev_time)[-8:]
    out.append("Warning events:" if warn else "No warning events.")
    out += [f"  [{e.reason}] {e.message} (x{e.count or 1})" for e in warn]

    try:
        logs = core().read_namespaced_pod_log(name, ns, container=p.spec.containers[0].name,
                                              tail_lines=20, previous=bool(restarts))
        out.append("Recent logs:\n" + _tail(logs, 2000))
    except ApiException:
        out.append("(no logs available yet)")

    findings = list(dict.fromkeys(f for f in findings if f))
    out.append("Heuristic findings:\n" + ("\n".join(f"* {f}" for f in findings) if findings
                                          else "* none matched; reason from events and logs, or use web_search / search_k8s_docs"))
    return "\n".join(out)


# ======================================================================
# TAVILY (live search)
# ======================================================================
K8S_DOC_DOMAINS = ["kubernetes.io", "docs.k3s.io", "helm.sh", "github.com", "stackoverflow.com", "serverfault.com"]


def _tavily():
    from tavily import TavilyClient
    return TavilyClient(api_key=os.environ["TAVILY_API_KEY"])


def _fmt_search(r) -> str:
    rows = [f"{x['title']}\n{x['url']}\n{x['content'][:400]}" for x in r.get("results", [])]
    return "\n\n".join(rows) or "No results."


@tool
@safe
def web_search(query: str, max_results: int = 4) -> str:
    """Search the live web with Tavily. Use for unfamiliar error messages, recent releases, CVEs, or anything not answerable from the cluster itself."""
    return _fmt_search(_tavily().search(query=query, max_results=max_results))


@tool
@safe
def search_k8s_docs(query: str) -> str:
    """Search Kubernetes-focused sources only (kubernetes.io, k3s docs, Helm, GitHub issues, StackOverflow) via Tavily. Prefer this for Kubernetes error messages and how-to questions."""
    return _fmt_search(_tavily().search(query=query, max_results=5, include_domains=K8S_DOC_DOMAINS))


@tool
@safe
def read_webpage(url: str) -> str:
    """Fetch and read the full text of a web page (via Tavily extract). Use after a search when a snippet isn't enough."""
    r = _tavily().extract(urls=url)
    results = r.get("results", [])
    if not results:
        return f"Could not extract content from {url}."
    return _tail(results[0].get("raw_content", ""), 4000)


# ======================================================================
ALL_TOOLS = [
    # read / inspect
    list_namespaces, list_pods, get_pod_details, get_pod_logs, get_events,
    list_deployments, get_rollout_status, list_services, check_service_endpoints,
    list_nodes, top_pods, list_pvcs, cluster_summary, find_unhealthy_pods, find_broken_services,
    # create / change
    create_namespace, create_pod, create_deployment, create_service, create_from_yaml,
    scale_deployment, restart_deployment, delete_resource,
    # diagnosis
    diagnose_pod,
    # live search
    web_search, search_k8s_docs, read_webpage,
]

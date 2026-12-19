import os
from kubernetes import client, config

_loaded = False


def _load():
    global _loaded
    if _loaded:
        return
    try:
        kc = os.getenv("KUBECONFIG")
        config.load_kube_config(config_file=kc) if kc else config.load_kube_config()
    except Exception:
        config.load_incluster_config()
    _loaded = True


def core():
    _load()
    return client.CoreV1Api()


def apps():
    _load()
    return client.AppsV1Api()


def custom():
    _load()
    return client.CustomObjectsApi()


def api_client():
    _load()
    return client.ApiClient()

#!/usr/bin/env bash
NS=bench
kubectl create namespace $NS || true
kubectl -n $NS create deployment healthy --image=nginx --replicas=2 || true
kubectl -n $NS create deployment broken-image --image=nginx:doesnotexist || true
kubectl -n $NS create deployment crashloop --image=busybox -- /bin/sh -c 'echo boom; exit 1' || true
kubectl -n $NS create service clusterip orphan --tcp=80:80 || true          # selector matches no pods
kubectl -n $NS run hungry --image=nginx --restart=Never \
  --overrides='{"spec":{"containers":[{"name":"hungry","image":"nginx","resources":{"requests":{"cpu":"64","memory":"512Gi"}}}]}}' || true
kubectl -n $NS create deployment web --image=nginx:1.27 || true
kubectl -n $NS set image deployment/web nginx=nginx:doesnotexist || true     # stuck rollout
kubectl -n $NS create deployment fat --image=nginx || true
kubectl -n $NS set resources deployment/fat --requests=cpu=500m,memory=512Mi || true   # over-provisioned
echo "bench namespace ready; remove with: kubectl delete namespace $NS"

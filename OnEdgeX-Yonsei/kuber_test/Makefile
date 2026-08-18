APP ?= k8s-demo
NAMESPACE ?= default
IMAGE ?= seungwon12/k8s-demo:0.5
FURIOSA_IMAGE ?= seungwon12/k8s-demo-furiosa:0.1
K8S_FILE ?= k8s.yaml
FURIOSA_K8S_FILE ?= k8s-rngd.yaml
KUBECTL ?= kubectl
DOCKER ?= sudo docker
KUBECONFIG ?= $(HOME)/.kube/config
NVIDIA_DEVICE_PLUGIN_VERSION ?= v0.17.1
NVIDIA_DEVICE_PLUGIN_URL ?= https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/$(NVIDIA_DEVICE_PLUGIN_VERSION)/deployments/static/nvidia-device-plugin.yml

.PHONY: help clean reset build push build-furiosa push-furiosa apply deploy deploy-furiosa recreate from-scratch hf-secret gpu-plugin-install gpu-plugin-status gpu-capacity status logs pf infer-llm infer-cv perf llm-128 cv-10 perf-llm perf-cv perf-host-setup

help:
	@echo "make clean      # 기존 k8s-demo 리소스 삭제"
	@echo "make reset      # 리소스+잔여 파드/레플리카셋 정리"
	@echo "make build      # docker image build"
	@echo "make push       # docker image push"
	@echo "make build-furiosa # Furiosa/RNGD docker image build"
	@echo "make push-furiosa  # Furiosa/RNGD docker image push"
	@echo "make apply      # kubectl apply"
	@echo "make deploy     # apply + rollout status"
	@echo "make deploy-furiosa # RNGD deployment apply + rollout status"
	@echo "make recreate   # clean + build + push + deploy (한 번에)"
	@echo "make from-scratch # reset + build + push + deploy (완전 초기화)"
	@echo "make hf-secret HF_TOKEN=... # HF 토큰 시크릿 생성/갱신"
	@echo "make gpu-plugin-install # NVIDIA device plugin 설치"
	@echo "make gpu-plugin-status  # NVIDIA plugin/RuntimeClass/노드 GPU 상태 확인"
	@echo "make gpu-capacity       # 노드 nvidia.com/gpu capacity 확인"
	@echo "make status     # deployment/pod/service 상태 확인"
	@echo "make logs       # deployment 로그 추적"
	@echo "make pf         # 포트포워딩 8080:80"
	@echo "make infer-llm  # LLM inference 테스트"
	@echo "make infer-cv   # CV inference 테스트"
	@echo "make perf       # perf 가능 여부 확인"
	@echo "make llm-128    # 파드 내부에서 128 토큰 생성 요청"
	@echo "make cv-10      # 파드 내부에서 이미지 10개 추론 요청"
	@echo "make perf-llm   # 파드 내부 LLM 요청 + perf stat"
	@echo "make perf-cv    # 파드 내부 CV 요청 + perf stat"
	@echo "make perf-host-setup # 호스트 perf sysctl 완화"

clean:
	KUBECONFIG=$(KUBECONFIG) $(KUBECTL) -n $(NAMESPACE) delete -f $(K8S_FILE) --ignore-not-found=true

reset: clean
	-KUBECONFIG=$(KUBECONFIG) $(KUBECTL) -n $(NAMESPACE) delete pod,rs -l app=$(APP) --ignore-not-found=true
	-KUBECONFIG=$(KUBECONFIG) $(KUBECTL) -n $(NAMESPACE) wait --for=delete pod -l app=$(APP) --timeout=120s

build:
	$(DOCKER) build -t $(IMAGE) .

push:
	$(DOCKER) push $(IMAGE)

build-furiosa:
	$(DOCKER) build -f Dockerfile.furiosa -t $(FURIOSA_IMAGE) .

push-furiosa:
	$(DOCKER) push $(FURIOSA_IMAGE)

apply:
	KUBECONFIG=$(KUBECONFIG) $(KUBECTL) -n $(NAMESPACE) apply -f $(K8S_FILE)

deploy: apply
	KUBECONFIG=$(KUBECONFIG) $(KUBECTL) -n $(NAMESPACE) rollout status deployment/$(APP)

deploy-furiosa:
	KUBECONFIG=$(KUBECONFIG) $(KUBECTL) -n $(NAMESPACE) apply -f $(FURIOSA_K8S_FILE)
	KUBECONFIG=$(KUBECONFIG) $(KUBECTL) -n $(NAMESPACE) rollout status deployment/$(APP)-rngd

recreate: clean build push deploy

from-scratch: reset build push deploy

hf-secret:
	@test -n "$(HF_TOKEN)" || (echo "HF_TOKEN 값을 넣어주세요. 예: make hf-secret HF_TOKEN=hf_xxx"; exit 1)
	KUBECONFIG=$(KUBECONFIG) $(KUBECTL) -n $(NAMESPACE) create secret generic hf-token --from-literal=token="$(HF_TOKEN)" --dry-run=client -o yaml | KUBECONFIG=$(KUBECONFIG) $(KUBECTL) apply -f -

gpu-plugin-install:
	KUBECONFIG=$(KUBECONFIG) $(KUBECTL) apply -f $(NVIDIA_DEVICE_PLUGIN_URL)

gpu-plugin-status:
	KUBECONFIG=$(KUBECONFIG) $(KUBECTL) get runtimeclass
	KUBECONFIG=$(KUBECONFIG) $(KUBECTL) get ds -A | rg -i 'nvidia|device-plugin' || true
	KUBECONFIG=$(KUBECONFIG) $(KUBECTL) get pods -A | rg -i 'nvidia|device-plugin' || true
	KUBECONFIG=$(KUBECONFIG) $(KUBECTL) get nodes -o custom-columns=NAME:.metadata.name,GPU:.status.capacity.nvidia\\.com/gpu

gpu-capacity:
	KUBECONFIG=$(KUBECONFIG) $(KUBECTL) get nodes -o custom-columns=NAME:.metadata.name,GPU:.status.capacity.nvidia\\.com/gpu

status:
	KUBECONFIG=$(KUBECONFIG) $(KUBECTL) -n $(NAMESPACE) get deploy $(APP)
	KUBECONFIG=$(KUBECONFIG) $(KUBECTL) -n $(NAMESPACE) get pods -l app=$(APP) -o wide
	KUBECONFIG=$(KUBECONFIG) $(KUBECTL) -n $(NAMESPACE) get svc $(APP)-svc

logs:
	KUBECONFIG=$(KUBECONFIG) $(KUBECTL) -n $(NAMESPACE) logs -f deployment/$(APP)

pf:
	KUBECONFIG=$(KUBECONFIG) $(KUBECTL) -n $(NAMESPACE) port-forward svc/$(APP)-svc 8080:80

infer-llm:
	curl -H "X-Request-Id: llm-make" "http://127.0.0.1:8080/generate-llm?tokens=128&prompt=edgeai"

infer-cv:
	curl -H "X-Request-Id: cv-make" "http://127.0.0.1:8080/infer-cv10?count=10"

perf:
	curl -H "X-Request-Id: perf-make" "http://127.0.0.1:8080/perf"

llm-128:
	KUBECONFIG=$(KUBECONFIG) NAMESPACE=$(NAMESPACE) APP=$(APP) TOKENS=128 ./scripts/pod_request.sh llm

cv-10:
	KUBECONFIG=$(KUBECONFIG) NAMESPACE=$(NAMESPACE) APP=$(APP) COUNT=10 ./scripts/pod_request.sh cv

perf-llm:
	KUBECONFIG=$(KUBECONFIG) NAMESPACE=$(NAMESPACE) APP=$(APP) TOKENS=128 ./scripts/pod_perf_request.sh llm

perf-cv:
	KUBECONFIG=$(KUBECONFIG) NAMESPACE=$(NAMESPACE) APP=$(APP) COUNT=10 ./scripts/pod_perf_request.sh cv

perf-host-setup:
	sudo sysctl -w kernel.perf_event_paranoid=1
	sudo sysctl -w kernel.kptr_restrict=0

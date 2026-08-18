import argparse
import os
import shutil
import torch
from pathlib import Path
from glob import glob


def convert_cv_model(model_name: str):
    """CV 모델(YOLO)을 ONNX로 변환"""
    from ultralytics import YOLO
    
    img_size = 640  # YOLO 모델은 보통 640 사용
    
    # 모델 이름에서 확장자 제거하여 폴더명 생성
    model_basename = model_name.replace(".pt", "")
    
    # ./outputs/gpu_artifacts/cv/{모델이름}/ 폴더에 저장
    onnx_dir = Path("./outputs/gpu_artifacts/cv") / model_basename
    onnx_dir.mkdir(parents=True, exist_ok=True)
    
    onnx_path = onnx_dir / f"{model_basename}.onnx"
    pt_path = onnx_dir / model_name
    
    # 디바이스 선택
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"모델 로드: {model_name} (device={device})")
    try:
        model = YOLO(model_name)
        model.to(device)
        print(f"✅ 모델 로드 성공: {model_name}")
    except Exception as e:
        print(f"❌ 모델 로드 실패: {e}")
        print(f"\n💡 사용 가능한 모델 목록:")
        print("   - yolov10n.pt, yolov10s.pt, yolov10m.pt, yolov10b.pt, yolov10l.pt, yolov10x.pt")
        print("   - yolov9t.pt, yolov9s.pt, yolov9m.pt, yolov9c.pt, yolov9e.pt")
        print("   - yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt")
        raise
    
    # .pt 파일이 다운로드되었거나 존재하면 onnx_dir로 복사하고 현재 위치 파일 삭제
    if os.path.exists(model_name):
        shutil.copy(model_name, pt_path)
        os.remove(model_name)  # 현재 위치의 .pt 파일 삭제
        print(f"✅ PyTorch 모델이 {pt_path} 에 저장되었습니다. (현재 위치 파일 삭제됨)")
    
    print("ONNX로 내보내는 중...")
    # ultralytics의 export 함수 사용
    _ = model.export(
        format="onnx",
        imgsz=img_size,
        opset=12,
        device=device,
        dynamic=False,
        simplify=False,
        half=False,
        int8=False,
        verbose=True,
    )
    
    # export() 함수가 현재 디렉토리에 파일을 생성하므로, 찾아서 복사 후 삭제
    onnx_filename = f"{model_basename}.onnx"
    possible_paths = [
        onnx_filename,  # 현재 디렉토리
        f"./{onnx_filename}",
        f"runs/onnx/{onnx_filename}",
        f"./runs/onnx/{onnx_filename}",
    ]
    
    found_path = None
    for path in possible_paths:
        if os.path.exists(path):
            found_path = path
            break
    
    # glob으로도 검색
    if found_path is None:
        all_onnx = sorted(glob(f"**/{onnx_filename}", recursive=True))
        # onnx_models/cv/ 경로는 제외하고 검색
        all_onnx = [p for p in all_onnx if "onnx_models/cv" not in p]
        if len(all_onnx) > 0:
            found_path = all_onnx[0]
    
    if found_path:
        shutil.copy(found_path, onnx_path)
        os.remove(found_path)  # 현재 위치의 ONNX 파일 삭제
        print(f"✅ ONNX 모델이 {onnx_path} 에 저장되었습니다. (원본 {found_path} 삭제됨)")
        
        # runs/onnx/ 디렉토리가 비어있으면 삭제
        runs_onnx_dir = Path("runs/onnx")
        if runs_onnx_dir.exists() and not any(runs_onnx_dir.iterdir()):
            runs_onnx_dir.rmdir()
            print("✅ 빈 runs/onnx/ 디렉토리 삭제됨")
    else:
        print("❌ ONNX 파일을 찾지 못했습니다. export 로그를 확인하세요.")
        print(f"현재 작업 디렉토리: {os.getcwd()}")


def convert_llm_model(model_name: str):
    """LLM 모델을 ONNX로 변환"""
    from optimum.exporters.onnx import main_export
    
    # 모델 이름에서 경로 추출 (예: meta-llama/Llama-2-7b-hf -> llama-2-7b-hf)
    model_basename = model_name.split("/")[-1].lower()
    
    # ./outputs/gpu_artifacts/llm/{모델이름}/ 폴더에 저장
    onnx_output_dir = Path("./outputs/gpu_artifacts/llm") / model_basename
    onnx_output_dir.mkdir(parents=True, exist_ok=True)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"ONNX 변환 시작 (optimum 사용, device={device})...")
    print(f"모델: {model_name}")
    
    try:
        # 모델을 ONNX로 변환
        main_export(
            model_name_or_path=model_name,
            output=str(onnx_output_dir),
            task="text-generation",
            device=device,
        )
        print(f"✅ ONNX 모델이 {onnx_output_dir}에 저장되었습니다.")
    except Exception as e:
        print(f"❌ ONNX 변환 실패: {e}")
        print("\n💡 필요한 패키지 설치:")
        print("   pip install optimum[onnxruntime]")
        raise


def main():
    parser = argparse.ArgumentParser(description="모델을 ONNX 형식으로 변환")
    parser.add_argument(
        "-model_type",
        type=str,
        required=True,
        choices=["cv", "llm"],
        help="모델 타입 선택: cv (YOLO 등 컴퓨터 비전) 또는 llm (언어 모델)",
    )
    parser.add_argument(
        "-model_name",
        type=str,
        required=True,
        help="변환할 모델 이름 (cv: yolov8n.pt, yolov10x.pt 등 / llm: meta-llama/Llama-2-7b-hf 등)",
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print(f"모델 변환 시작")
    print(f"타입: {args.model_type.upper()}")
    print(f"모델: {args.model_name}")
    print("="*60)
    
    try:
        if args.model_type == "cv":
            convert_cv_model(args.model_name)
        elif args.model_type == "llm":
            convert_llm_model(args.model_name)
        
        print("\n" + "="*60)
        print("✅ 변환 완료!")
        print("="*60)
        
    except Exception as e:
        print("\n" + "="*60)
        print(f"❌ 변환 실패: {e}")
        print("="*60)
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
"""촬영한 KSL 예제 영상에서 키포인트만 뽑는다 (NIA 정답 데이터 없이도 돌아간다).

evaluate_examples.py와 같은 추출(같은 함수, 같은 MediaPipe 설정, 같은 저장 위치)을 하지만,
NIA 정답(output/keypoints/kr_*)과 비교하는 단계는 하지 않는다. 그래서 NIA 데이터가 없는 PC에서
add_reference.py에 넘길 키포인트를 만들 때 쓴다.

사용법 (프로젝트 루트에서):
    .venv\\Scripts\\python.exe tools\\ksl\\extract_examples.py data\\example\\no\\normal\\no_normal_20261215_101010.mp4 ...
    .venv\\Scripts\\python.exe tools\\ksl\\extract_examples.py --word no --cls normal --since 20261215
        # data/example/no/normal 에서 파일 이름의 날짜가 20261215 이후인 영상만
    --unmirror     카메라가 좌우 반전된 영상을 저장한 경우 (evaluate_examples.py와 같은 뜻)
    --re-extract   이미 뽑은 키포인트도 다시 뽑기

출력: output/example_evaluate/keypoint/<word>/<class>/<video>.json  (evaluate_examples.py와 같은 곳)
끝나면 add_reference.py에 그대로 붙여 쓸 수 있는 명령을 출력한다.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "tools")]
from evaluate_examples import OUT, extract  # noqa: E402  (같은 추출 함수를 그대로 쓴다)


def pick_videos(args):
    """명령줄에 준 영상, 또는 --word / --cls / --since 로 고른 data/example 영상."""
    if args.videos:
        return [Path(v) for v in args.videos]
    folder = ROOT / "data" / "example" / args.word / args.cls
    videos = sorted(folder.glob("*.mp4"))
    if args.since:
        # 파일 이름: <word>_<class>_<YYYYmmdd>_<HHMMSS>.mp4
        videos = [v for v in videos if "_".join(v.stem.split("_")[-2:]) >= args.since]
    return videos


def main():
    parser = argparse.ArgumentParser(description="KSL 예제 영상 키포인트만 추출")
    parser.add_argument("videos", nargs="*", help="영상 파일 (data/example/<word>/<class>/*.mp4)")
    parser.add_argument("--word", help="영상을 직접 주지 않을 때: 단어 폴더 (예: no, hello)")
    parser.add_argument("--cls", default="normal", help="유형 폴더 (기본 normal)")
    parser.add_argument("--since", help="이 날짜(시각) 이후 영상만, 예: 20261215 또는 20261215_1300")
    parser.add_argument("--unmirror", action="store_true")
    parser.add_argument("--re-extract", action="store_true")
    args = parser.parse_args()
    if not args.videos and not args.word:
        parser.error("영상 파일을 주거나 --word 를 주세요")

    videos = pick_videos(args)
    if not videos:
        raise SystemExit("고른 영상이 없습니다")

    from keypoints import save_json
    sys.stdout.reconfigure(errors="replace")
    done = {}
    for i, video in enumerate(videos, 1):
        if not video.is_file():
            raise SystemExit(f"영상이 없습니다: {video}")
        word, cls = video.parent.parent.name, video.parent.name
        kp_path = OUT / "keypoint" / word / cls / f"{video.stem}.json"
        if kp_path.is_file() and not args.re_extract:
            print(f"[{i}/{len(videos)}] 이미 있음: {kp_path.relative_to(ROOT)}")
        else:
            kp_path.parent.mkdir(parents=True, exist_ok=True)
            save_json(extract(video, args.unmirror), str(kp_path))
            print(f"[{i}/{len(videos)}] {video.name} -> {kp_path.relative_to(ROOT)}")
        done.setdefault(word, []).append(kp_path.relative_to(ROOT))

    print("\n정답으로 등록하려면:")
    for word, paths in done.items():
        print(f".venv\\Scripts\\python.exe tools\\ksl\\add_reference.py {word} " + " ".join(str(p) for p in paths))


if __name__ == "__main__":
    main()

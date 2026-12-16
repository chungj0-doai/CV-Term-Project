1. Sources
    extract_frames.py | 영상 검사 및 프레임 추출
    test_pairs.py | 축소·회전 영상 생성 및 평가
    panorama.py | 핵심 파노라마 생성 알고리즘
    experiments.py | 비교 실험 E1a~E9
    main.py | Baseline 및 비교 실험 실행
    diagnose.py | Homography 투영 오류 진단
    mark_points.py | 수동 대응점 지정
    review_matches.py | E1a 수동 매칭 판정
    plot_e3.py | E3 결과 그래프 재생성
    plot_e8.py | E8 결과 그래프 재생성
    final_panorama.py | 최종 파노라마 생성

2. Frame Extraction

    python extract_frames.py data/set1.MOV --set 1 --overlap 0.75 -o data/set1_frames_75
    python extract_frames.py data/set2.MOV --set 2 --overlap 0.80 -o data/set2_frames_80
    python extract_frames.py data/set1.MOV --set 1 --every 5 -o data/every_5_frames

기존 추출 프레임이 있는 경우 생략 가능

3. Baseline Panorama

    python main.py --panorama

4. Experiments

    python main.py --experiment E1a
    python main.py --experiment E1b
    python main.py --experiment E2
    python main.py --experiment E3
    python main.py --experiment E4
    python main.py --experiment E5
    python main.py --experiment E6
    python main.py --experiment E7
    python main.py --experiment E8
    python main.py --experiment E9

실험 결과는 results/E1a~E9에 각각 저장됨.

5. Additional Scripts

#Manual Check Points

    python mark_points.py E3
    python mark_points.py E7

기존 JSON 파일이 있는 경우 생략 가능.

#Manual Match Review (E1a)

    python review_matches.py

- 1: Correct
- 0: Incorrect
- 2: Uncertain

기존 manual_review.csv는 최종 수동 판정 결과이므로 보존.

#Diagnostics and Visualization

    python diagnose.py
    python plot_e3.py
    python plot_e8.py

6. Final Panorama

    python final_panorama.py

Output:

- results/final/set1_panorama.png
- results/final/set2_panorama.png
- results/final/set1_matches.csv
- results/final/set2_matches.csv

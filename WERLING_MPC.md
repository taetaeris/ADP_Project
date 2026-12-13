# Berlin SIM · Werling + Adaptive PP + MPC V2

기존 Forza 환경을 불러온 뒤 저장소 루트에서 빌드합니다.

```bash
source /opt/ros/humble/setup.bash
source /home/misys/forza_ws/race_stack/install/setup.bash
colcon build --packages-select controller_cpp stack_master spline_planner perception state_machine particle_filter --executor sequential
source install/setup.bash
ros2 launch stack_master base_system_launch.xml racecar_version:=SIM map_name:=berlin sim:=True pose_source:=pf
```

별도 터미널에서 같은 환경과 위 작업공간의 install/setup.bash를 불러옵니다. 기존 평가 절차에 따라 장애물을 배치하고 PF 초기 위치를 확인한 뒤 아래 명령으로 주행합니다. 다른 /drive 발행기는 먼저 종료합니다.

```bash
ros2 launch stack_master werling_mpc_launch.xml
```

- dev의 spliner가 FrenetTrajectoryPlanner로 회피 경로를 생성합니다.
- controller_cpp의 MPC 모드는 Adaptive PP의 기본 조향을 예측 보정합니다. TRAILING에서는 PP가 추종 간격을 제어합니다. LTV-MPC는 실행하지 않습니다.
- StopFix V2의 추적기가 이미 지나친 정적 장애물의 미갱신 기록을 만료시킵니다.
- 기존 head_to_head_launch.xml을 직접 실행할 때의 기본 모드는 그대로입니다.

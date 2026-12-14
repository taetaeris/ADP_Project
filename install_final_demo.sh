#!/usr/bin/env bash
set -eo pipefail

REPO_URL="https://github.com/taetaeris/ADP_Project.git"
BRANCH="dev"
STACK_DIR="/home/misys/forza_ws/race_stack"
OUT_HIST="/home/misys/git_commit_history.txt"

echo "============================================================"
echo "[1/5] Checking race_stack directory and Git configuration..."
echo "============================================================"
if [ ! -d "${STACK_DIR}/.git" ]; then
    echo "ERROR: ${STACK_DIR} is not a git repository."
    exit 1
fi
git config --global --add safe.directory "${STACK_DIR}"

echo "============================================================"
echo "[2/5] Verifying Python dependencies (osqp, scipy, numpy)..."
echo "============================================================"
MISSING_PKGS=()
for pkg in osqp scipy numpy; do
    if ! python3 -c "import ${pkg}" >/dev/null 2>&1; then
        MISSING_PKGS+=("${pkg}")
    fi
done
if [ ${#MISSING_PKGS[@]} -gt 0 ]; then
    echo "Installing missing Python packages: ${MISSING_PKGS[*]}"
    pip3 install --no-cache-dir "${MISSING_PKGS[@]}"
else
    echo "All required Python packages are already installed."
fi

echo "============================================================"
echo "[3/5] Fetching team code (${BRANCH}) while preserving stock race_manager & sim.yaml..."
echo "============================================================"
cd "${STACK_DIR}"
STOCK_HEAD=$(git rev-parse HEAD)
if git remote get-url team >/dev/null 2>&1; then
    git remote set-url team "${REPO_URL}"
else
    git remote add team "${REPO_URL}"
fi
GIT_TERMINAL_PROMPT=0 git fetch team "${BRANCH}"
git checkout -f -B "${BRANCH}" "team/${BRANCH}"
git reset --hard "team/${BRANCH}"
# Keep grader/stock race_manager and sim.yaml untouched (do not overwrite final_setting)
git checkout "${STOCK_HEAD}" -- utilities/nodes/race_manager stack_master/config/SIM/sim.yaml
echo "Checked out commit: $(git log -1 --oneline)"

echo "============================================================"
echo "[4/5] Building team ROS 2 packages (excluding race_manager)..."
echo "============================================================"
source /opt/ros/humble/setup.bash
if [ -f "${STACK_DIR}/.activate_forza.sh" ]; then
    source "${STACK_DIR}/.activate_forza.sh" >/dev/null 2>&1 || true
fi
colcon build --packages-select \
    ltv_mpc_controller \
    spline_planner \
    particle_filter \
    perception_cpp \
    perception \
    state_machine \
    stack_master

echo "============================================================"
echo "[5/5] Verifying installation and exporting commit history..."
echo "============================================================"
source "${STACK_DIR}/install/setup.bash"
ros2 pkg prefix ltv_mpc_controller >/dev/null
ros2 pkg prefix spline_planner >/dev/null
ros2 pkg prefix perception_cpp >/dev/null
test -f "${STACK_DIR}/stack_master/maps/berlin/global_waypoints.json"
git log --stat > "${OUT_HIST}"

echo "Installation complete! Ready to run final demo."

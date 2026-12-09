#!/usr/bin/env bash

# Unified Snakemake Pipeline Runner
# Supports both parallel and sequential batch execution
# Usage:
#   ./run_snakemake_pipeline.sh --parallel 18 19      # Run batches in parallel
#   ./run_snakemake_pipeline.sh --sequential 15 16 11 # Run batches sequentially
#   ./run_snakemake_pipeline.sh 13 14                 # Default: sequential

# Use pixi environment from repo root
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1,2}"
# CORES is the total budget, shared across concurrent batches (maximum 256).
CORES="${CORES:-256}"

# Memory monitoring function
monitor_memory() {
    local snake_pid=$1
    local batch_name=$2
    local log_file="outputs/snakemake_logs/memory_${batch_name}.log"

    # Create log directory if it doesn't exist
    mkdir -p "$(dirname "$log_file")"

    echo "Memory monitoring started for $batch_name at $(date)" > "$log_file"

    while kill -0 "$snake_pid" 2>/dev/null; do
        local timestamp=$(date '+%H:%M:%S')
        local mem_info=$(free -h | grep Mem | awk '{print $3"/"$2}')
        local swap_info=$(free -h | grep Swap | awk '{print $3"/"$2}')
        local swap_pct=$(free | grep Swap | awk '{if($2>0) print int($3/$2*100); else print 0}')

        local message="$timestamp: RAM: $mem_info SWAP: $swap_info"

        if [ "$swap_pct" -gt 20 ]; then
            message="$message ⚠️  SWAP: $swap_pct%"
            echo "$message" | tee -a "$log_file"
            sleep 180  # Monitor more frequently when swap is high
        else
            echo "$message" >> "$log_file"
            sleep 900  # Normal 15-minute interval
        fi
    done

    echo "Memory monitoring finished for $batch_name at $(date)" >> "$log_file"
}

# Function to run batch with memory monitoring (sets LAST_SNAKE_PID and LAST_MONITOR_PID in parent shell)
run_batch_with_monitoring() {
    mkdir -p "outputs/snakemake_logs/"

    local batch_num=$1
    local snakefile="inputs/snakemake_files/Snakefile_batch${batch_num}"
    local log_file="outputs/snakemake_logs/snakemake_batch${batch_num}.log"

    echo "Starting batch $batch_num at $(date)"

    # Refuse execution unless input hashes and metadata/code snapshots are recorded first.
    nohup pixi run --locked --manifest-path "$REPO_ROOT/pyproject.toml" python launch_provenance.py \
        --batch "$batch_num" -- snakemake \
        --snakefile "$snakefile" \
        --rerun-incomplete \
        --cores "$CORES" < /dev/null > "$log_file" 2>&1 &

    LAST_SNAKE_PID=$!
    echo "Snakemake PID: $LAST_SNAKE_PID for batch $batch_num"

    # Start memory monitoring in background
    monitor_memory "$LAST_SNAKE_PID" "batch${batch_num}" < /dev/null >/dev/null 2>&1 &
    LAST_MONITOR_PID=$!
}

# Function to wait for batch and report status
wait_for_batch() {
    local batch_num=$1
    local snake_pid=$2
    local monitor_pid=$3

    # Wait for snakemake to complete
    wait "$snake_pid"
    local snake_exit_code=$?

    # Stop memory monitoring
    kill "$monitor_pid" 2>/dev/null || true

    if [ $snake_exit_code -eq 0 ]; then
        echo "Batch $batch_num completed successfully at $(date)"
    else
        echo "Batch $batch_num failed with exit code $snake_exit_code at $(date)"
    fi

    return $snake_exit_code
}

# Parse command line arguments
MODE="sequential"  # Default mode
BATCHES=()

if [ $# -eq 0 ]; then
    echo "Usage: $0 [--parallel|--sequential] batch1 [batch2 ...]"
    echo "Examples:"
    echo "  $0 --parallel 18 19       # Run batches 18 and 19 in parallel"
    echo "  $0 --sequential 15 16 11  # Run batches sequentially"
    echo "  $0 13 14                  # Run batches 13 and 14 sequentially (default)"
    exit 1
fi

# Parse mode flag if present
if [[ "$1" == "--parallel" ]]; then
    MODE="parallel"
    shift
elif [[ "$1" == "--sequential" ]]; then
    MODE="sequential"
    shift
fi

# Collect batch numbers
BATCHES=("$@")
if ! [[ "$CORES" =~ ^[1-9][0-9]*$ ]] || [ "$CORES" -gt 256 ] || [ "${#BATCHES[@]}" -eq 0 ]; then
    echo "Require at least one batch and an integer total CORES budget from 1 to 256" >&2
    exit 1
fi
declare -A SEEN_BATCHES=()
for batch in "${BATCHES[@]}"; do
    if [[ -n "${SEEN_BATCHES[$batch]:-}" ]]; then
        echo "Duplicate batch: $batch" >&2
        exit 1
    fi
    SEEN_BATCHES[$batch]=1
done
if [ "$MODE" = "parallel" ]; then
    CORES=$((CORES / ${#BATCHES[@]}))
    if [ "$CORES" -lt 1 ]; then
        echo "Not enough cores for the requested concurrent batches" >&2
        exit 1
    fi
fi

# Validate batch numbers
for batch in "${BATCHES[@]}"; do
    if ! [[ "$batch" =~ ^[0-9]+$ ]]; then
        echo "Error: Invalid batch number '$batch'. Must be a number."
        exit 1
    fi

    snakefile="inputs/snakemake_files/Snakefile_batch${batch}"
    if [ ! -f "$snakefile" ]; then
        echo "Error: Snakefile not found: $snakefile"
        exit 1
    fi
done

echo "==========================================="
echo "VarChAMP Snakemake Pipeline Runner"
echo "==========================================="
echo "Mode: $MODE"
echo "Batches: ${BATCHES[@]}"
echo "Start time: $(date)"
echo ""

if [ "$MODE" == "parallel" ]; then
    # Parallel execution mode
    echo "Running batches in parallel..."
    echo ""

    declare -A BATCH_PIDS
    declare -A MONITOR_PIDS

    # Start all batches
    for batch in "${BATCHES[@]}"; do
        run_batch_with_monitoring "$batch"
        BATCH_PIDS[$batch]=$LAST_SNAKE_PID
        MONITOR_PIDS[$batch]=$LAST_MONITOR_PID
        echo ""
    done

    echo "All batches started. Waiting for completion..."
    echo ""

    # Wait for all batches to complete
    FAILED_BATCHES=()
    for batch in "${BATCHES[@]}"; do
        snake_pid=${BATCH_PIDS[$batch]}
        monitor_pid=${MONITOR_PIDS[$batch]}

        if ! wait_for_batch "$batch" "$snake_pid" "$monitor_pid"; then
            FAILED_BATCHES+=($batch)
        fi
        echo ""
    done

    # Report final status
    echo "==========================================="
    if [ ${#FAILED_BATCHES[@]} -eq 0 ]; then
        echo "All batches completed successfully at $(date)"
        echo "==========================================="
        exit 0
    else
        echo "Some batches failed at $(date)"
        echo "Failed batches: ${FAILED_BATCHES[@]}"
        echo "==========================================="
        echo "Check logs in outputs/snakemake_logs/ for details"
        exit 1
    fi

else
    # Sequential execution mode
    echo "Running batches sequentially..."
    echo ""

    for batch in "${BATCHES[@]}"; do
        echo "==========================================="
        echo "Running Batch $batch"
        echo "==========================================="

        run_batch_with_monitoring "$batch"
        snake_pid=$LAST_SNAKE_PID
        monitor_pid=$LAST_MONITOR_PID

        if ! wait_for_batch "$batch" "$snake_pid" "$monitor_pid"; then
            echo ""
            echo "ERROR: Batch $batch failed"
            echo "Stopping pipeline. Check log: outputs/snakemake_logs/snakemake_batch${batch}.log"
            exit 1
        fi

        echo ""
    done

    echo "==========================================="
    echo "All batches completed successfully at $(date)"
    echo "==========================================="
    echo "Completed batches: ${BATCHES[@]}"
fi
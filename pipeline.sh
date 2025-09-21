#!/bin/bash



cd /workspace && PYTHONPATH=/workspace /data/venv/jigsaw/bin/accelerate launch --config_file kaggle_reddit/src/accelerate_config.yaml kaggle_reddit/src/train.py   



# # Jigsaw Competition Inference Pipeline
# # Simplified version with proper path handling

# set -e  # Exit on any error

# # Configuration
# PYTHON_BIN="/data/venv/jigsaw/bin/python3"
# PROJECT_ROOT="/workspace/kaggle_reddit"
# SRC_DIR="${PROJECT_ROOT}/src"
# DATA_DIR="${PROJECT_ROOT}/data"

# # Colors for output
# GREEN='\033[0;32m'
# YELLOW='\033[1;33m'
# RED='\033[0;31m'
# NC='\033[0m'

# log() {
#     echo -e "${GREEN}[$(date +'%H:%M:%S')] $1${NC}"
# }

# warn() {
#     echo -e "${YELLOW}[$(date +'%H:%M:%S')] WARNING: $1${NC}"
# }

# error() {
#     echo -e "${RED}[$(date +'%H:%M:%S')] ERROR: $1${NC}"
#     exit 1
# }

# # Setup environment
# setup() {
#     log "Setting up environment..."

#     cd "$PROJECT_ROOT"
#     export PYTHONPATH="${SRC_DIR}:$PYTHONPATH"

#     # Create output directory
#     mkdir -p "$DATA_DIR"

#     # Check required files
#     [ ! -f "$PROJECT_ROOT/jigsaw-agile-community-rules/test.csv" ] && error "test.csv not found"
#     [ ! -f "$SRC_DIR/constants.py" ] && error "constants.py not found"

#     log "Environment setup complete ✓"
# }

# # Test basic functionality
# test_basic() {
#     log "Testing basic functionality..."
#     cd "$PROJECT_ROOT"

#     # Create a simple test inline
#     cat > temp_test.py << 'EOF'
# import sys
# sys.path.append('/workspace/kaggle_reddit/src')

# import pandas as pd
# from constants import DATA_PATH, OUTPUT_PATH
# from utils import build_prompt
# import os

# print("=== Simple Pipeline Test ===")

# # Step 1: Test data loading
# print("Step 1: Testing data loading...")
# test_df = pd.read_csv(f"{DATA_PATH}/test.csv").head(3)
# print(f"✓ Loaded {len(test_df)} test samples")

# # Step 2: Test prompt building
# print("Step 2: Testing prompt building...")
# test_df['positive_example'] = "This is spam content"
# test_df['negative_example'] = "This is helpful content"

# for idx, row in test_df.iterrows():
#     prompt = build_prompt(row)
#     print(f"✓ Built prompt for row {idx} ({len(prompt)} chars)")
#     if idx == 0:
#         print(f"Sample prompt:\n{prompt[:300]}...")

# # Step 3: Create dummy predictions
# print("Step 3: Creating dummy predictions...")
# dummy_predictions = pd.DataFrame({
#     'row_id': test_df['row_id'],
#     'rule_violation': [0.3, 0.7, 0.5]  # dummy probabilities
# })

# # Ensure output directory exists
# os.makedirs(OUTPUT_PATH, exist_ok=True)

# # Save dummy submission
# dummy_predictions.to_csv(f"{OUTPUT_PATH}/submission_qwen.csv", index=False)
# print(f"✓ Saved dummy submission to {OUTPUT_PATH}/submission_qwen.csv")

# print("\n=== Test Complete ===")
# print("Basic functionality working!")
# EOF

#     $PYTHON_BIN temp_test.py
#     rm temp_test.py
#     log "Basic test complete ✓"
# }

# # Run inference with 0.5B model
# run_inference() {
#     log "Running Qwen 0.5B inference..."

#     cd "$SRC_DIR"

#     if [ -f "${DATA_DIR}/submission_qwen.csv" ] && [ "$1" != "--force" ]; then
#         log "Predictions already exist (use --force to regenerate)"
#     else
#         log "Starting inference (this may take a while)..."
#         if $PYTHON_BIN inference.py; then
#             log "VLLM inference completed successfully"
#         else
#             warn "VLLM inference failed, using dummy predictions from test"
#             cd "$PROJECT_ROOT"
#             test_basic > /dev/null 2>&1 || true
#         fi
#     fi

#     log "Inference complete ✓"
# }

# # Create ensemble submission
# create_ensemble() {
#     log "Creating ensemble submission..."

#     cd "$SRC_DIR"
#     $PYTHON_BIN ensemble.py

#     log "Ensemble complete ✓"
# }

# # Evaluate results
# evaluate() {
#     log "Evaluating results..."

#     if [ -f "${DATA_DIR}/val_split.csv" ]; then
#         log "Validation data found, running evaluation..."
#         cd "$PROJECT_ROOT"

#         cat > temp_eval.py << 'EOF'
# import sys
# sys.path.append('/workspace/kaggle_reddit/src')
# import pandas as pd
# from constants import OUTPUT_PATH

# try:
#     # Quick evaluation
#     val_df = pd.read_csv(f"{OUTPUT_PATH}/val_split.csv")
#     sub_df = pd.read_csv(f"{OUTPUT_PATH}/submission_qwen.csv")

#     print(f"Validation samples: {len(val_df)}")
#     print(f"Submission samples: {len(sub_df)}")
#     print(f"Rule violation range: {sub_df['rule_violation'].min():.3f} - {sub_df['rule_violation'].max():.3f}")
#     print(f"Mean prediction: {sub_df['rule_violation'].mean():.3f}")
# except Exception as e:
#     print(f"Evaluation failed: {e}")
# EOF

#         $PYTHON_BIN temp_eval.py
#         rm temp_eval.py
#     else
#         log "No validation data, skipping evaluation"
#     fi

#     log "Evaluation complete ✓"
# }

# # Show results
# show_results() {
#     log "Results summary:"
#     echo

#     if [ -d "$DATA_DIR" ]; then
#         echo "Output files:"
#         ls -la "$DATA_DIR"/*.csv 2>/dev/null || echo "No CSV files found"
#         echo

#         if [ -f "${DATA_DIR}/submission_final.csv" ]; then
#             echo "Final submission preview:"
#             head -5 "${DATA_DIR}/submission_final.csv"
#         elif [ -f "${DATA_DIR}/submission_qwen.csv" ]; then
#             echo "Qwen submission preview:"
#             head -5 "${DATA_DIR}/submission_qwen.csv"
#         fi
#     fi
# }

# # Main pipeline
# main() {
#     log "Starting Jigsaw Competition Pipeline"

#     setup
#     test_basic
#     run_inference "$@"
#     create_ensemble
#     evaluate
#     show_results

#     log "Pipeline complete! 🎉"
# }

# # Parse command line arguments
# case "${1:-all}" in
#     "setup")
#         setup
#         ;;
#     "test")
#         setup
#         test_basic
#         ;;
#     "inference")
#         setup
#         run_inference "${@:2}"
#         ;;
#     "ensemble")
#         setup
#         create_ensemble
#         ;;
#     "eval")
#         setup
#         evaluate
#         ;;
#     "results")
#         show_results
#         ;;
#     "all")
#         main "$@"
#         ;;
#     *)
#         echo "Usage: $0 [setup|test|inference|ensemble|eval|results|all] [--force]"
#         echo
#         echo "Commands:"
#         echo "  setup     - Setup environment"
#         echo "  test      - Test basic functionality"
#         echo "  inference - Run model inference (--force to regenerate)"
#         echo "  ensemble  - Create ensemble submission"
#         echo "  eval      - Evaluate results"
#         echo "  results   - Show results summary"
#         echo "  all       - Run complete pipeline"
#         exit 1
#         ;;
# esac
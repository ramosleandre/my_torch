##
## MY_TORCH Makefile
##

all:
	@echo "No compilation needed (Python project)"
	@echo ""
	@echo "Available commands:"
	@echo "  make test      - Test the analyzer"
	@echo "  make prepare   - Prepare dataset"
	@echo "  make train     - Train the network"
	@echo "  make clean     - Remove cache files"
	@echo "  make fclean    - Remove cache and models"
	@echo "  make re        - Retrain from scratch"

test:
	@echo "Running unit tests..."
	@export PYTHONPATH="$$(pwd):$$PYTHONPATH"; \
	for file in test/*.py; do \
		echo "Testing $$file..."; \
		python3 $$file || exit 1; \
	done
	@echo "All tests passed!"

prepare:
	@echo "Preparing dataset..."
	python3 prepare_dataset.py

train:
	@echo "Training network..."
	python3 train_real.py

clean:
	@echo "Cleaning cache..."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name "*.pyo" -delete 2>/dev/null || true

fclean: clean
	@echo "Removing models..."
	rm -f my_torch_network.nn my_torch_network_simple.nn my_torch_network_full.nn 2>/dev/null || true

re: fclean train

.PHONY: all test prepare train clean fclean re

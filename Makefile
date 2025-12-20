##
## MY_TORCH Makefile
##

# Binary names (as per subject requirements)
ANALYZER = my_torch_analyzer
GENERATOR = my_torch_generator

all: $(ANALYZER) $(GENERATOR)
	@echo "✓ Binaries built successfully:"
	@echo "  - $(ANALYZER)"
	@echo "  - $(GENERATOR)"
	@echo ""
	@echo "Available commands:"
	@echo "  make test      - Run unit tests"
	@echo "  make prepare   - Prepare dataset"
	@echo "  make train     - Train the network"
	@echo "  make clean     - Remove cache files"
	@echo "  make fclean    - Remove cache, models and binaries"
	@echo "  make re        - Rebuild everything"

# Build analyzer (ensure it's executable)
$(ANALYZER): my_torch/*.py my_torch/**/*.py
	@echo "Building $(ANALYZER)..."
	@chmod +x $(ANALYZER)
	@touch $(ANALYZER)

# Build generator (ensure it's executable)
$(GENERATOR): my_torch/models/*.py my_torch/utils/*.py
	@echo "Building $(GENERATOR)..."
	@chmod +x $(GENERATOR)
	@touch $(GENERATOR)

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
	@echo "Cleaning cache and temporary files..."
	@echo "Note: Model files (.nn) are preserved"
	@echo "Note: $(ANALYZER) and $(GENERATOR) are source files, not removed"

re: fclean all

.PHONY: all test prepare train clean fclean re

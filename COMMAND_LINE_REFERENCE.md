# Command Line Reference for AdaptiveISP Demos

## 📋 Overview

This document provides the correct command-line arguments for all demo scripts in the AdaptiveISP project.

## 🚀 adaptive_isp_demo.py

### Supported Arguments

```bash
python adaptive_isp_demo.py [OPTIONS]

Arguments:
  --input INPUT            Input image path or directory (default: test_data/876.png)
  --isp_weights ISP_WEIGHTS    AdaptiveISP pre-trained model path (optional)
  --yolo_weights YOLO_WEIGHTS  YOLO detection model path (optional)
  --output OUTPUT          Output directory (default: results)
  --batch                  Enable batch processing mode
  --create_test           Create synthetic test image if input not found
  --help                  Show help message
```

### Usage Examples

#### Single Image Processing
```bash
# Basic usage with default settings
python adaptive_isp_demo.py

# Process specific image
python adaptive_isp_demo.py --input test_data/876.png --output my_results

# With pre-trained models (if available)
python adaptive_isp_demo.py \
    --input test_data/876.png \
    --output results \
    --isp_weights models/isp_model.pth \
    --yolo_weights models/yolo_weights.pt
```

#### Batch Processing
```bash
# Process all images in a directory
python adaptive_isp_demo.py --input test_data/ --output batch_results --batch

# Process directory with custom models
python adaptive_isp_demo.py \
    --input test_data/ \
    --output batch_results \
    --batch \
    --isp_weights models/isp_model.pth
```

#### Create Test Images
```bash
# Create synthetic test image if input doesn't exist
python adaptive_isp_demo.py \
    --input synthetic_test.png \
    --output results \
    --create_test
```

## 🔧 performance_analyzer.py

### Supported Arguments

```bash
python performance_analyzer.py [OPTIONS]

Arguments:
  --input_dir INPUT_DIR        Input image directory (required)
  --output_dir OUTPUT_DIR      Output analysis result directory (default: performance_analysis)
  --baseline_results FILE      Traditional ISP result JSON file (optional)
  --adaptive_results FILE      Adaptive ISP result JSON file (optional)
  --help                      Show help message
```

### Usage Examples

```bash
# Basic performance analysis
python performance_analyzer.py --input_dir test_data

# Custom output directory
python performance_analyzer.py \
    --input_dir test_data \
    --output_dir my_analysis

# Compare with existing results
python performance_analyzer.py \
    --input_dir test_data \
    --output_dir comparison_analysis \
    --baseline_results baseline_results.json \
    --adaptive_results adaptive_results.json
```

## 📊 generate_quantitative_results.py

### Supported Arguments

```bash
python generate_quantitative_results.py [OPTIONS]

Arguments:
  --output_dir DIR         Output directory for results (default: quantitative_results)
  --scenarios NUM          Number of test scenarios (default: 4, max: 8)
  --iterations NUM         Iterations per scenario for reliability (default: 3)
  --help                  Show help message
```

### Usage Examples

```bash
# Generate results with default settings
python generate_quantitative_results.py

# Comprehensive analysis
python generate_quantitative_results.py \
    --scenarios 8 \
    --iterations 5 \
    --output_dir comprehensive_results

# Quick test with minimal settings
python generate_quantitative_results.py \
    --scenarios 2 \
    --iterations 1 \
    --output_dir quick_test
```

## 🎮 Interactive Demos

### quick_start_demo.py
```bash
# No command line arguments - runs automatically
python quick_start_demo.py
```

### isp_pipeline_demo.py
```bash
# No command line arguments - runs automatically
python isp_pipeline_demo.py
```

### isp_comparison_tool.py
```bash
# GUI application - no command line arguments
python isp_comparison_tool.py
```

## 🐚 Shell Scripts

### start_demo.sh (Linux/Mac)
```bash
# Interactive menu-driven launcher
./start_demo.sh

# Make executable if needed
chmod +x start_demo.sh
```

### start_demo.bat (Windows)
```cmd
# Interactive menu-driven launcher
start_demo.bat
```

## ❌ Common Errors and Solutions

### Error: "unrecognized arguments"

**Problem:** Using unsupported command-line arguments

**Example Error:**
```bash
adaptive_isp_demo.py: error: unrecognized arguments: --device cpu --batch_size 1
```

**Solution:** Use only the supported arguments listed above:
```bash
# ❌ Incorrect
python adaptive_isp_demo.py --input test.png --device cpu --batch_size 1

# ✅ Correct
python adaptive_isp_demo.py --input test.png --output results
```

### Error: "No module named 'skimage'"

**Problem:** Missing optional dependency

**Solution:** 
```bash
# Install the missing dependency
pip install scikit-image

# Or continue with simplified version (warning is harmless)
```

### Error: "Input image not found"

**Solution:**
```bash
# Use --create_test to generate synthetic image
python adaptive_isp_demo.py --input test.png --create_test

# Or provide existing image path
python adaptive_isp_demo.py --input test_data/876.png
```

## 🔍 Debugging Tips

### Verbose Output
Most scripts provide detailed output. Look for:
- Warning messages (usually harmless)
- Processing progress indicators
- File paths for generated results

### Check Generated Files
After running demos, verify these files are created:
- `results/` directory with comparison images
- `*.json` files with parameters and metrics
- `*.png` files with visualizations
- `*.txt` or `*.md` files with reports

### Virtual Environment
Always use the virtual environment:
```bash
# Activate first
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows

# Then run commands
python adaptive_isp_demo.py --input test_data/876.png
```

## 📚 Quick Reference Summary

| Script | Purpose | Key Arguments | Output |
|--------|---------|---------------|---------|
| `adaptive_isp_demo.py` | Main demo | `--input`, `--output`, `--batch` | Comparison images, JSON results |
| `performance_analyzer.py` | Performance analysis | `--input_dir`, `--output_dir` | Statistical reports, charts |
| `generate_quantitative_results.py` | Chapter 3.2 results | `--scenarios`, `--iterations` | Tables, statistics, visualizations |
| `quick_start_demo.py` | Quick demo | None | Summary report, basic charts |
| `isp_pipeline_demo.py` | ISP pipeline demo | None | Pipeline visualization |
| `isp_comparison_tool.py` | GUI comparison | None | Interactive interface |

This reference ensures you use the correct command-line arguments for all AdaptiveISP demo scripts.


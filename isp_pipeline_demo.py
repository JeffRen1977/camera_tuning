#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ISP Pipeline Demonstration Environment

This module provides a simplified, programmable ISP pipeline environment
for demonstration and educational purposes. It simulates the core features of real camera ISP,
including denoising, sharpening, white balance, tone mapping and other modules.

Each module is designed as an independent function that receives images and adjustable parameters,
and outputs processed images. This modular design allows the ISP pipeline
to be flexibly combined and debugged.

Author: Based on AdaptiveISP paper implementation
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Dict, Any
import time


class ISPModule:
    """ISP module base class"""
    
    def __init__(self, name: str, parameters: Dict[str, Any]):
        self.name = name
        self.parameters = parameters
        self.enabled = True
    
    def process(self, image: np.ndarray) -> np.ndarray:
        """HandleImage"""
        if not self.enabled:
            return image
        return self._apply_filter(image)
    
    def _apply_filter(self, image: np.ndarray) -> np.ndarray:
        """Subclass needs to implement specific filtering logic"""
        raise NotImplementedError
    
    def get_parameter_info(self) -> Dict[str, Any]:
        """GetParameterInformation"""
        return {
            'name': self.name,
            'parameters': self.parameters,
            'enabled': self.enabled
        }


class ExposureModule(ISPModule):
    """Exposure adjustment module"""
    
    def __init__(self, exposure_value: float = 0.0):
        super().__init__("ExposureAdjustment", {'exposure': exposure_value})
    
    def _apply_filter(self, image: np.ndarray) -> np.ndarray:
        exposure = self.parameters['exposure']
        # Exposure adjustment: multiply by 2 to the power of exposure
        adjusted = image * (2 ** exposure)
        return np.clip(adjusted, 0.0, 1.0)


class GammaModule(ISPModule):
    """Gamma correction module"""
    
    def __init__(self, gamma: float = 1.0):
        super().__init__("Gamma Correction", {'gamma': gamma})
    
    def _apply_filter(self, image: np.ndarray) -> np.ndarray:
        gamma = self.parameters['gamma']
        # Gamma correction: power function transformation
        corrected = np.power(np.clip(image, 0.001, 1.0), gamma)
        return np.clip(corrected, 0.0, 1.0)


class WhiteBalanceModule(ISPModule):
    """White balance module"""
    
    def __init__(self, rgb_gains: List[float] = None):
        if rgb_gains is None:
            rgb_gains = [1.0, 1.0, 1.0]
        super().__init__("White Balance", {'rgb_gains': rgb_gains})
    
    def _apply_filter(self, image: np.ndarray) -> np.ndarray:
        gains = np.array(self.parameters['rgb_gains']).reshape(1, 1, 3)
        balanced = image * gains
        return np.clip(balanced, 0.0, 1.0)


class DenoiseModule(ISPModule):
    """Denoising module"""
    
    def __init__(self, strength: float = 0.5):
        super().__init__("Denoising", {'strength': strength})
    
    def _apply_filter(self, image: np.ndarray) -> np.ndarray:
        strength = self.parameters['strength']
        if strength <= 0:
            return image
        
        # Convert to uint8 for denoising
        img_uint8 = (image * 255).astype(np.uint8)
        
        # Use bilateral filtering for denoising
        d = int(9 * strength)  # Filter diameter
        sigma_color = 75 * strength
        sigma_space = 75 * strength
        
        denoised = cv2.bilateralFilter(img_uint8, d, sigma_color, sigma_space)
        
        return denoised.astype(np.float32) / 255.0


class SharpenModule(ISPModule):
    """Sharpening module"""
    
    def __init__(self, strength: float = 0.5):
        super().__init__("Sharpening", {'strength': strength})
    
    def _apply_filter(self, image: np.ndarray) -> np.ndarray:
        strength = self.parameters['strength']
        if strength <= 0:
            return image
        
        # Create sharpening kernel
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]]) * strength + (1 - strength) * np.eye(3)
        
        # ApplicationSharpening
        sharpened = cv2.filter2D(image, -1, kernel)
        return np.clip(sharpened, 0.0, 1.0)


class ContrastModule(ISPModule):
    """Contrast adjustment module"""
    
    def __init__(self, contrast: float = 0.0):
        super().__init__("Contrast adjustment", {'contrast': contrast})
    
    def _apply_filter(self, image: np.ndarray) -> np.ndarray:
        contrast = self.parameters['contrast']
        # Contrast adjustment：Line性变换
        adjusted = image * (1 + contrast)
        return np.clip(adjusted, 0.0, 1.0)


class SaturationModule(ISPModule):
    """Saturation adjustment module"""
    
    def __init__(self, saturation: float = 1.0):
        super().__init__("SaturationAdjustment", {'saturation': saturation})
    
    def _apply_filter(self, image: np.ndarray) -> np.ndarray:
        saturation = self.parameters['saturation']
        
        # Convert to HSV space
        hsv = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        hsv = hsv.astype(np.float32)
        
        # AdjustmentSaturation
        hsv[:, :, 1] *= saturation
        hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
        
        # Convert back to RGB
        rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        return rgb.astype(np.float32) / 255.0


class ToneMappingModule(ISPModule):
    """Tone mapping module"""
    
    def __init__(self, tone_curve: List[float] = None):
        if tone_curve is None:
            tone_curve = [0.0, 0.25, 0.5, 0.75, 1.0]  # Default linear curve
        super().__init__("Tone mapping", {'tone_curve': tone_curve})
    
    def _apply_filter(self, image: np.ndarray) -> np.ndarray:
        curve = self.parameters['tone_curve']
        
        # CreateFindTable
        x = np.linspace(0, 1, len(curve))
        y = np.array(curve)
        
        # Interpolate values to create complete lookup table
        lut = np.interp(np.linspace(0, 1, 256), x, y)
        
        # ApplicationTone mapping
        mapped = lut[(image * 255).astype(np.uint8)]
        return mapped.astype(np.float32) / 255.0


class ColorCorrectionModule(ISPModule):
    """Color correction module"""
    
    def __init__(self, ccm_matrix: np.ndarray = None):
        if ccm_matrix is None:
            ccm_matrix = np.eye(3)  # Default identity matrix (no correction)
        super().__init__("Color correction", {'ccm_matrix': ccm_matrix})
    
    def _apply_filter(self, image: np.ndarray) -> np.ndarray:
        ccm = self.parameters['ccm_matrix']
        
        # ApplicationColor correction矩阵
        corrected = np.dot(image.reshape(-1, 3), ccm.T).reshape(image.shape)
        return np.clip(corrected, 0.0, 1.0)


class ISPPipeline:
    """ISP pipeline class"""
    
    def __init__(self):
        self.modules: List[ISPModule] = []
        self.processing_times: Dict[str, float] = {}
    
    def add_module(self, module: ISPModule) -> None:
        """Add ISP module"""
        self.modules.append(module)
    
    def remove_module(self, module_name: str) -> None:
        """Remove ISP module"""
        self.modules = [m for m in self.modules if m.name != module_name]
    
    def enable_module(self, module_name: str) -> None:
        """Enable module"""
        for module in self.modules:
            if module.name == module_name:
                module.enabled = True
                break
    
    def disable_module(self, module_name: str) -> None:
        """Disable module"""
        for module in self.modules:
            if module.name == module_name:
                module.enabled = False
                break
    
    def process_image(self, image: np.ndarray, measure_time: bool = True) -> np.ndarray:
        """HandleImage"""
        result = image.copy()
        self.processing_times.clear()
        
        for module in self.modules:
            if measure_time:
                start_time = time.time()
            
            result = module.process(result)
            
            if measure_time:
                elapsed = time.time() - start_time
                self.processing_times[module.name] = elapsed
        
        return result
    
    def get_pipeline_info(self) -> Dict[str, Any]:
        """Get pipeline information"""
        return {
            'modules': [m.get_parameter_info() for m in self.modules],
            'processing_times': self.processing_times,
            'total_modules': len(self.modules),
            'enabled_modules': len([m for m in self.modules if m.enabled])
        }
    
    def visualize_pipeline(self, save_path: str = None) -> None:
        """Visualize pipeline"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        y_pos = 0
        colors = ['lightblue', 'lightgreen', 'lightcoral', 'lightyellow', 
                 'lightpink', 'lightgray', 'lightcyan', 'lightsteelblue']
        
        for i, module in enumerate(self.modules):
            color = colors[i % len(colors)]
            if not module.enabled:
                color = 'lightgray'
            
            # Draw module box
            rect = plt.Rectangle((0, y_pos), 10, 1, facecolor=color, 
                               edgecolor='black', linewidth=1)
            ax.add_patch(rect)
            
            # Add module name
            ax.text(5, y_pos + 0.5, module.name, ha='center', va='center', 
                   fontsize=10, weight='bold')
            
            # Add arrow
            if i < len(self.modules) - 1:
                ax.arrow(5, y_pos, 0, -1.2, head_width=0.3, head_length=0.1, 
                        fc='black', ec='black')
            
            y_pos -= 1.5
        
        ax.set_xlim(-1, 11)
        ax.set_ylim(y_pos - 1, 1)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title('ISP pipeline structure', fontsize=14, weight='bold')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


def create_baseline_pipeline() -> ISPPipeline:
    """Create traditional ISP pipeline (fixed parameters)"""
    pipeline = ISPPipeline()
    
    # Add traditional ISP modules with fixed parameters
    pipeline.add_module(ExposureModule(exposure_value=0.0))
    pipeline.add_module(WhiteBalanceModule(rgb_gains=[1.0, 1.0, 1.0]))
    pipeline.add_module(GammaModule(gamma=2.2))
    pipeline.add_module(DenoiseModule(strength=0.3))
    pipeline.add_module(SharpenModule(strength=0.4))
    pipeline.add_module(ContrastModule(contrast=0.1))
    pipeline.add_module(SaturationModule(saturation=1.1))
    
    return pipeline


def create_adaptive_pipeline() -> ISPPipeline:
    """Create adaptive ISP pipeline (adjustable parameters)"""
    pipeline = ISPPipeline()
    
    # Add all possible ISP modules, parameters will be dynamically adjusted at runtime
    pipeline.add_module(ExposureModule(exposure_value=0.0))
    pipeline.add_module(GammaModule(gamma=1.0))
    pipeline.add_module(WhiteBalanceModule(rgb_gains=[1.0, 1.0, 1.0]))
    pipeline.add_module(SharpenModule(strength=0.0))
    pipeline.add_module(DenoiseModule(strength=0.0))
    pipeline.add_module(ToneMappingModule())
    pipeline.add_module(ContrastModule(contrast=0.0))
    pipeline.add_module(SaturationModule(saturation=1.0))
    pipeline.add_module(ColorCorrectionModule())
    
    return pipeline


def demo_isp_pipeline():
    """Demonstrate ISP pipeline features"""
    print("=" * 60)
    print("ISP pipeline demonstration")
    print("=" * 60)
    
    # Create test image
    test_image = create_test_image()
    
    # Create traditional ISP pipeline
    print("\n1. Create traditional ISP pipeline...")
    baseline_pipeline = create_baseline_pipeline()
    baseline_pipeline.visualize_pipeline()
    
    # HandleImage
    print("\n2. HandleTestImage...")
    baseline_result = baseline_pipeline.process_image(test_image)
    
    # Display processing time and information
    pipeline_info = baseline_pipeline.get_pipeline_info()
    print(f"\nTraditional ISP pipeline information:")
    print(f"- Number of modules: {pipeline_info['total_modules']}")
    print(f"- Enable module: {pipeline_info['enabled_modules']}")
    print(f"- Processing time:")
    total_time = sum(pipeline_info['processing_times'].values())
    for module, time_taken in pipeline_info['processing_times'].items():
        print(f"  * {module}: {time_taken:.4f}s")
    print(f"  * Total: {total_time:.4f}s")
    
    # Create adaptive ISP pipeline
    print("\n3. Create adaptive ISP pipeline...")
    adaptive_pipeline = create_adaptive_pipeline()
    
    # Dynamically adjust parameters (simulate AI tuning)
    print("\n4. 动态AdjustmentParameter...")
    adaptive_pipeline.modules[0].parameters['exposure'] = 0.3  # Add exposure
    adaptive_pipeline.modules[1].parameters['gamma'] = 1.8    # Adjustmentgamma
    adaptive_pipeline.modules[4].parameters['strength'] = 0.6  # EnhancementDenoising
    adaptive_pipeline.modules[5].parameters['strength'] = 0.7  # EnhancementSharpening
    
    # HandleImage
    adaptive_result = adaptive_pipeline.process_image(test_image)
    
    # DisplayResultComparison
    print("\n5. ResultComparison...")
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(test_image)
    plt.title('Original image')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(baseline_result)
    plt.title('TraditionalISP')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(adaptive_result)
    plt.title('AdaptiveISP')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('isp_pipeline_demo.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\nDemonstration completed!")
    print("This demonstration shows the modular design of ISP pipeline and parameter tuning process.")


def create_test_image() -> np.ndarray:
    """Create test image"""
    # Create a test image containing various features
    height, width = 400, 400
    image = np.zeros((height, width, 3), dtype=np.float32)
    
    # Add gradient background
    for i in range(height):
        for j in range(width):
            image[i, j] = [i/height, j/width, (i+j)/(height+width)]
    
    # Add some geometric shapes
    cv2.rectangle(image, (50, 50), (150, 150), (1, 0, 0), -1)
    cv2.circle(image, (300, 100), 50, (0, 1, 0), -1)
    cv2.ellipse(image, (200, 300), (80, 40), 45, 0, 360, (0, 0, 1), -1)
    
    # Add some noise
    noise = np.random.normal(0, 0.05, image.shape)
    image = np.clip(image + noise, 0, 1)
    
    return image


if __name__ == "__main__":
    demo_isp_pipeline()


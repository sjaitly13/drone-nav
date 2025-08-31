"""
Obstacle Detection Module for Drone Navigation
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
import torch
from ultralytics import YOLO


class ObstacleDetector:
    """Computer vision-based obstacle detection"""
    
    def __init__(self, threshold: float = 0.5, max_detections: int = 10, fov: float = 90):
        self.threshold = threshold
        self.max_detections = max_detections
        self.fov = fov  # Field of view in degrees
        
        # Initialize YOLO model for object detection
        try:
            self.yolo_model = YOLO('yolov8n.pt')
        except:
            self.yolo_model = None
            print("Warning: YOLO model not available. Using basic detection.")
        
        # Initialize basic detection parameters
        self.min_contour_area = 100
        self.distance_estimation_factor = 1000
        
    def detect_obstacles(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Detect obstacles in the given image"""
        if self.yolo_model is not None:
            return self._detect_with_yolo(image)
        else:
            return self._detect_basic(image)
    
    def _detect_with_yolo(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Detect obstacles using YOLO model"""
        results = self.yolo_model(image, conf=self.threshold)
        detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    # Calculate center and size
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    width = x2 - x1
                    height = y2 - y1
                    
                    # Estimate distance based on object size
                    distance = self._estimate_distance(width, height, class_id)
                    
                    # Calculate angle from center
                    image_center_x = image.shape[1] / 2
                    angle = np.arctan2(center_x - image_center_x, image_center_x) * 180 / np.pi
                    
                    detection = {
                        'bbox': [x1, y1, x2, y2],
                        'center': [center_x, center_y],
                        'size': [width, height],
                        'confidence': confidence,
                        'class_id': class_id,
                        'distance': distance,
                        'angle': angle
                    }
                    detections.append(detection)
        
        # Sort by distance and limit number of detections
        detections.sort(key=lambda x: x['distance'])
        return detections[:self.max_detections]
    
    def _detect_basic(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Basic obstacle detection using contour analysis"""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Apply threshold
        _, thresh = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > self.min_contour_area:
                # Get bounding rectangle
                x, y, w, h = cv2.boundingRect(contour)
                
                # Calculate center
                center_x = x + w / 2
                center_y = y + h / 2
                
                # Estimate distance based on area
                distance = self.distance_estimation_factor / (area + 1)
                
                # Calculate angle from center
                image_center_x = image.shape[1] / 2
                angle = np.arctan2(center_x - image_center_x, image_center_x) * 180 / np.pi
                
                detection = {
                    'bbox': [x, y, x + w, y + h],
                    'center': [center_x, center_y],
                    'size': [w, h],
                    'confidence': 0.8,  # Default confidence for basic detection
                    'class_id': 0,  # Generic obstacle class
                    'distance': distance,
                    'angle': angle,
                    'area': area
                }
                detections.append(detection)
        
        # Sort by distance and limit number of detections
        detections.sort(key=lambda x: x['distance'])
        return detections[:self.max_detections]
    
    def _estimate_distance(self, width: float, height: float, class_id: int) -> float:
        """Estimate distance to object based on its size"""
        # Known object sizes (in pixels at 1 meter distance)
        known_sizes = {
            0: 100,  # person
            2: 80,   # car
            5: 60,   # bus
            7: 70,   # truck
            16: 30,  # dog
            17: 25,  # horse
            39: 20,  # bottle
            41: 15,  # cup
            73: 40,  # laptop
        }
        
        # Get known size for this class, default to 50
        known_size = known_sizes.get(class_id, 50)
        
        # Estimate distance using inverse square law
        object_size = max(width, height)
        distance = known_size / (object_size + 1)
        
        return distance
    
    def get_obstacle_map(self, detections: List[Dict[str, Any]], 
                        image_shape: Tuple[int, int]) -> np.ndarray:
        """Convert detections to a 2D obstacle map"""
        height, width = image_shape[:2]
        obstacle_map = np.zeros((height, width), dtype=np.uint8)
        
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Ensure coordinates are within image bounds
            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width - 1))
            y2 = max(0, min(y2, height - 1))
            
            # Draw filled rectangle
            cv2.rectangle(obstacle_map, (x1, y1), (x2, y2), 255, -1)
        
        return obstacle_map
    
    def filter_detections_by_distance(self, detections: List[Dict[str, Any]], 
                                    max_distance: float) -> List[Dict[str, Any]]:
        """Filter detections by maximum distance"""
        return [d for d in detections if d['distance'] <= max_distance]
    
    def filter_detections_by_angle(self, detections: List[Dict[str, Any]], 
                                  max_angle: float) -> List[Dict[str, Any]]:
        """Filter detections by maximum angle from center"""
        return [d for d in detections if abs(d['angle']) <= max_angle]
    
    def get_closest_obstacle(self, detections: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Get the closest obstacle from detections"""
        if not detections:
            return None
        
        return min(detections, key=lambda x: x['distance'])
    
    def get_obstacle_density(self, detections: List[Dict[str, Any]], 
                           image_area: float) -> float:
        """Calculate obstacle density in the image"""
        if not detections:
            return 0.0
        
        total_obstacle_area = sum(d['size'][0] * d['size'][1] for d in detections)
        return total_obstacle_area / image_area
    
    def visualize_detections(self, image: np.ndarray, 
                           detections: List[Dict[str, Any]]) -> np.ndarray:
        """Visualize detections on the image"""
        vis_image = image.copy()
        
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Draw bounding box
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw center point
            center_x, center_y = detection['center']
            cv2.circle(vis_image, (int(center_x), int(center_y)), 3, (255, 0, 0), -1)
            
            # Add text with distance
            distance_text = f"{detection['distance']:.1f}m"
            cv2.putText(vis_image, distance_text, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return vis_image
    
    def get_info(self) -> Dict[str, Any]:
        """Get detector information"""
        return {
            'threshold': self.threshold,
            'max_detections': self.max_detections,
            'fov': self.fov,
            'yolo_available': self.yolo_model is not None,
            'min_contour_area': self.min_contour_area
        }

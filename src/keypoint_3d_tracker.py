import cv2
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d import Axes3D
import json
import os
from datetime import datetime
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from scipy.spatial.transform import Rotation as R
from sklearn.cluster import DBSCAN


@dataclass
class KeyPoint3D:
    """3D Keypoint sınıfı"""
    x: float
    y: float
    z: float
    confidence: float
    timestamp: float
    
    def to_dict(self):
        return {
            'x': self.x, 'y': self.y, 'z': self.z,
            'confidence': self.confidence, 'timestamp': self.timestamp
        }


@dataclass
class Object3DPose:
    """3D nesne pose bilgisi"""
    position: np.ndarray  # [x, y, z]
    rotation: np.ndarray  # Euler angles [rx, ry, rz]
    keypoints: List[KeyPoint3D]
    bbox: Tuple[int, int, int, int]  # [x1, y1, x2, y2]
    timestamp: float
    object_id: int
    
    def to_dict(self):
        return {
            'position': self.position.tolist(),
            'rotation': self.rotation.tolist(),
            'keypoints': [kp.to_dict() for kp in self.keypoints],
            'bbox': self.bbox,
            'timestamp': self.timestamp,
            'object_id': self.object_id
        }


class KeypointDetector:
    """Keypoint detection için gelişmiş sistem"""
    
    def __init__(self):
        self.orb = cv2.ORB_create(nfeatures=500)
        self.sift = cv2.SIFT_create()
        self.fast = cv2.FastFeatureDetector_create()
        
    def detect_corner_keypoints(self, image_crop: np.ndarray, bbox: Tuple[int, int, int, int]) -> List[KeyPoint3D]:
        """Corner detection ile keypoint'leri tespit et"""
        gray = cv2.cvtColor(image_crop, cv2.COLOR_BGR2GRAY) if len(image_crop.shape) == 3 else image_crop
        
        # Harris corner detection
        corners = cv2.goodFeaturesToTrack(
            gray, maxCorners=20, qualityLevel=0.01, minDistance=10, blockSize=3
        )
        
        keypoints = []
        if corners is not None:
            for i, corner in enumerate(corners):
                x, y = corner.ravel()
                # Basit z tahminlemesi (derinlik)
                z = self._estimate_depth_from_intensity(gray, int(x), int(y))
                kp = KeyPoint3D(
                    x=float(x + bbox[0]), 
                    y=float(y + bbox[1]), 
                    z=z,
                    confidence=0.8,
                    timestamp=datetime.now().timestamp()
                )
                keypoints.append(kp)
                
        return keypoints
    
    def detect_sift_keypoints(self, image_crop: np.ndarray, bbox: Tuple[int, int, int, int]) -> List[KeyPoint3D]:
        """SIFT ile keypoint detection"""
        gray = cv2.cvtColor(image_crop, cv2.COLOR_BGR2GRAY) if len(image_crop.shape) == 3 else image_crop
        
        keypoints_cv, descriptors = self.sift.detectAndCompute(gray, None)
        
        keypoints = []
        for kp in keypoints_cv[:15]:  # En güçlü 15 keypoint
            x, y = kp.pt
            z = self._estimate_depth_from_intensity(gray, int(x), int(y))
            keypoint_3d = KeyPoint3D(
                x=float(x + bbox[0]),
                y=float(y + bbox[1]),
                z=z,
                confidence=kp.response,
                timestamp=datetime.now().timestamp()
            )
            keypoints.append(keypoint_3d)
            
        return keypoints
    
    def detect_geometric_keypoints(self, image_crop: np.ndarray, bbox: Tuple[int, int, int, int]) -> List[KeyPoint3D]:
        """Geometrik şekil analizi ile keypoint detection"""
        gray = cv2.cvtColor(image_crop, cv2.COLOR_BGR2GRAY) if len(image_crop.shape) == 3 else image_crop
        
        # Edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Contour bulma
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        keypoints = []
        for contour in contours:
            if cv2.contourArea(contour) > 50:  # Minimum alan filtresi
                # Contour approximation
                epsilon = 0.02 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)
                
                # Köşe noktalarını keypoint olarak ekle
                for point in approx:
                    x, y = point[0]
                    z = self._estimate_depth_from_intensity(gray, x, y)
                    kp = KeyPoint3D(
                        x=float(x + bbox[0]),
                        y=float(y + bbox[1]),
                        z=z,
                        confidence=0.7,
                        timestamp=datetime.now().timestamp()
                    )
                    keypoints.append(kp)
                    
        return keypoints
    
    def _estimate_depth_from_intensity(self, gray_image: np.ndarray, x: int, y: int) -> float:
        """Intensity değerinden basit derinlik tahmini"""
        if 0 <= x < gray_image.shape[1] and 0 <= y < gray_image.shape[0]:
            intensity = gray_image[y, x]
            # Normalizasyon: koyu alanlar daha uzak, açık alanlar daha yakın
            depth = (255 - intensity) / 255.0 * 100  # 0-100 birim arasında
            return depth
        return 50.0  # Default derinlik


class Motion3DTracker:
    """3D motion tracking sistemi"""
    
    def __init__(self, max_history: int = 30):
        self.object_histories: Dict[int, List[Object3DPose]] = {}
        self.max_history = max_history
        # TrackerCSRT kaldırıldı, basit tracking kullanıyoruz
        
    def add_object_pose(self, object_pose: Object3DPose):
        """Yeni nesne pose'u ekleme"""
        if object_pose.object_id not in self.object_histories:
            self.object_histories[object_pose.object_id] = []
            
        self.object_histories[object_pose.object_id].append(object_pose)
        
        # Maksimum geçmiş sınırı
        if len(self.object_histories[object_pose.object_id]) > self.max_history:
            self.object_histories[object_pose.object_id].pop(0)
    
    def calculate_motion_vector(self, object_id: int) -> Optional[np.ndarray]:
        """Hareket vektörü hesaplama"""
        if object_id not in self.object_histories or len(self.object_histories[object_id]) < 2:
            return None
            
        poses = self.object_histories[object_id]
        last_pose = poses[-1]
        prev_pose = poses[-2]
        
        motion_vector = last_pose.position - prev_pose.position
        return motion_vector
    
    def calculate_rotation_change(self, object_id: int) -> Optional[np.ndarray]:
        """Rotasyon değişimi hesaplama"""
        if object_id not in self.object_histories or len(self.object_histories[object_id]) < 2:
            return None
            
        poses = self.object_histories[object_id]
        last_pose = poses[-1]
        prev_pose = poses[-2]
        
        rotation_change = last_pose.rotation - prev_pose.rotation
        return rotation_change
    
    def predict_next_position(self, object_id: int) -> Optional[np.ndarray]:
        """Sonraki pozisyon tahmini"""
        if object_id not in self.object_histories or len(self.object_histories[object_id]) < 3:
            return None
            
        poses = self.object_histories[object_id]
        
        # Linear extrapolation
        velocities = []
        for i in range(len(poses) - 1):
            vel = poses[i+1].position - poses[i].position
            velocities.append(vel)
            
        avg_velocity = np.mean(velocities, axis=0)
        predicted_position = poses[-1].position + avg_velocity
        
        return predicted_position


class Pose3DEstimator:
    """3D pose estimation sistemi"""
    
    def __init__(self):
        # Kamera kalibrasyonu (örnek değerler)
        self.camera_matrix = np.array([
            [800, 0, 320],
            [0, 800, 240],
            [0, 0, 1]
        ], dtype=np.float32)
        
        self.dist_coeffs = np.zeros((4, 1))
        
    def estimate_pose_from_keypoints(self, keypoints: List[KeyPoint3D], bbox: Tuple[int, int, int, int]) -> Tuple[np.ndarray, np.ndarray]:
        """Keypoint'lerden 3D pose tahmini"""
        if len(keypoints) < 4:
            # Yetersiz keypoint, bbox'tan basit tahmin
            return self._estimate_pose_from_bbox(bbox)
        
        # Keypoint'leri numpy array'e dönüştür
        image_points = np.array([(kp.x, kp.y) for kp in keypoints], dtype=np.float32)
        
        # 3D model noktaları (basit dikdörtgen prizma)
        object_3d_points = self._generate_3d_model_points(len(keypoints))
        
        # PnP ile pose estimation
        success, rotation_vector, translation_vector = cv2.solvePnP(
            object_3d_points, image_points, self.camera_matrix, self.dist_coeffs
        )
        
        if success:
            # Euler açılarına dönüştür
            rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
            euler_angles = self._rotation_matrix_to_euler(rotation_matrix)
            
            return translation_vector.flatten(), euler_angles
        else:
            return self._estimate_pose_from_bbox(bbox)
    
    def _generate_3d_model_points(self, num_points: int) -> np.ndarray:
        """3D model noktaları oluşturma"""
        # Basit dikdörtgen prizma modeli
        width, height, depth = 50, 30, 20
        
        model_points = []
        
        # Köşe noktaları
        corners = [
            [-width/2, -height/2, 0],
            [width/2, -height/2, 0],
            [width/2, height/2, 0],
            [-width/2, height/2, 0],
            [-width/2, -height/2, depth],
            [width/2, -height/2, depth],
            [width/2, height/2, depth],
            [-width/2, height/2, depth]
        ]
        
        model_points.extend(corners)
        
        # Ek noktalar ekle
        while len(model_points) < num_points:
            # Yüzey üzerinde rastgele noktalar
            x = np.random.uniform(-width/2, width/2)
            y = np.random.uniform(-height/2, height/2)
            z = np.random.uniform(0, depth)
            model_points.append([x, y, z])
        
        return np.array(model_points[:num_points], dtype=np.float32)
    
    def _estimate_pose_from_bbox(self, bbox: Tuple[int, int, int, int]) -> Tuple[np.ndarray, np.ndarray]:
        """Bbox'tan basit pose tahmini"""
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        
        # Basit pozisyon tahmini
        position = np.array([center_x, center_y, 100.0])
        
        # Basit rotasyon tahmini (bbox oranından)
        width = x2 - x1
        height = y2 - y1
        aspect_ratio = width / height if height > 0 else 1
        
        rotation = np.array([0, 0, np.arctan(aspect_ratio - 1)])
        
        return position, rotation
    
    def _rotation_matrix_to_euler(self, rotation_matrix: np.ndarray) -> np.ndarray:
        """Rotation matrix'i Euler açılarına dönüştürme"""
        r = R.from_matrix(rotation_matrix)
        return r.as_euler('xyz', degrees=False)


class Visualizer3D:
    """3D görselleştirme sistemi"""
    
    def __init__(self, figsize: Tuple[int, int] = (15, 10)):
        self.fig = plt.figure(figsize=figsize)
        self.ax_3d = self.fig.add_subplot(221, projection='3d')
        self.ax_2d = self.fig.add_subplot(222)
        self.ax_motion = self.fig.add_subplot(223)
        self.ax_keypoints = self.fig.add_subplot(224)
        
        plt.tight_layout()
        
    def visualize_3d_scene(self, object_poses: List[Object3DPose], roi_bbox: Tuple[int, int, int, int]):
        """3D sahne görselleştirmesi"""
        self.ax_3d.clear()
        
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        
        for i, pose in enumerate(object_poses):
            color = colors[i % len(colors)]
            
            # Nesne pozisyonu
            self.ax_3d.scatter(pose.position[0], pose.position[1], pose.position[2], 
                             c=color, s=100, label=f'Object {pose.object_id}')
            
            # Keypoint'ler
            for kp in pose.keypoints:
                self.ax_3d.scatter(kp.x, kp.y, kp.z, c=color, s=20, alpha=0.6)
            
            # Koordinat eksenleri (pose orientation)
            self._draw_coordinate_axes(pose.position, pose.rotation, color)
        
        self.ax_3d.set_xlabel('X')
        self.ax_3d.set_ylabel('Y')
        self.ax_3d.set_zlabel('Z')
        self.ax_3d.set_title('3D Scene Reconstruction')
        self.ax_3d.legend()
        
    def _draw_coordinate_axes(self, position: np.ndarray, rotation: np.ndarray, color: str):
        """Koordinat eksenleri çizme"""
        # Rotation matrix oluştur
        r = R.from_euler('xyz', rotation)
        rotation_matrix = r.as_matrix()
        
        # Eksen vektörleri
        axis_length = 30
        axes = np.array([[axis_length, 0, 0], [0, axis_length, 0], [0, 0, axis_length]])
        rotated_axes = rotation_matrix @ axes.T
        
        # X ekseni - kırmızı
        self.ax_3d.plot([position[0], position[0] + rotated_axes[0, 0]], 
                       [position[1], position[1] + rotated_axes[1, 0]], 
                       [position[2], position[2] + rotated_axes[2, 0]], 'r-', alpha=0.7)
        
        # Y ekseni - yeşil
        self.ax_3d.plot([position[0], position[0] + rotated_axes[0, 1]], 
                       [position[1], position[1] + rotated_axes[1, 1]], 
                       [position[2], position[2] + rotated_axes[2, 1]], 'g-', alpha=0.7)
        
        # Z ekseni - mavi
        self.ax_3d.plot([position[0], position[0] + rotated_axes[0, 2]], 
                       [position[1], position[1] + rotated_axes[1, 2]], 
                       [position[2], position[2] + rotated_axes[2, 2]], 'b-', alpha=0.7)
    
    def visualize_motion_tracking(self, motion_tracker: Motion3DTracker):
        """Hareket takibi görselleştirmesi"""
        self.ax_motion.clear()
        
        for object_id, poses in motion_tracker.object_histories.items():
            if len(poses) < 2:
                continue
                
            # Pozisyon trajektorisi
            positions = np.array([pose.position for pose in poses])
            times = [pose.timestamp for pose in poses]
            
            self.ax_motion.plot(positions[:, 0], positions[:, 1], 
                              marker='o', label=f'Object {object_id}')
        
        self.ax_motion.set_xlabel('X Position')
        self.ax_motion.set_ylabel('Y Position')
        self.ax_motion.set_title('Motion Trajectory (Top View)')
        self.ax_motion.legend()
        self.ax_motion.grid(True)
    
    def visualize_keypoints_2d(self, image: np.ndarray, object_poses: List[Object3DPose]):
        """2D keypoint görselleştirmesi"""
        self.ax_2d.clear()
        self.ax_2d.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        
        for i, pose in enumerate(object_poses):
            color = colors[i % len(colors)]
            
            # Bbox çizme
            x1, y1, x2, y2 = pose.bbox
            rect = Rectangle((x1, y1), x2-x1, y2-y1, linewidth=2, 
                           edgecolor=color, facecolor='none')
            self.ax_2d.add_patch(rect)
            
            # Keypoint'ler
            for kp in pose.keypoints:
                self.ax_2d.scatter(kp.x, kp.y, c=color, s=30, alpha=0.8)
        
        self.ax_2d.set_title('2D Keypoints Detection')
        self.ax_2d.axis('off')
    
    def save_visualization(self, output_path: str):
        """Görselleştirmeyi kaydetme"""
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()


class KeyPoint3DTracker:
    """Ana 3D keypoint tracking sistemi"""
    
    def __init__(self, output_dir: str = "output/3d_tracking"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        self.keypoint_detector = KeypointDetector()
        self.pose_estimator = Pose3DEstimator()
        self.motion_tracker = Motion3DTracker()
        self.visualizer = Visualizer3D()
        
        self.object_counter = 0
        
    def process_detections(self, image: np.ndarray, detections, roi_bbox: Tuple[int, int, int, int]) -> List[Object3DPose]:
        """Detection'ları işleyip 3D pose'ları çıkarma"""
        object_poses = []
        
        for i, bbox in enumerate(detections.xyxy):
            x1, y1, x2, y2 = map(int, bbox)
            
            # ROI crop
            image_crop = image[y1:y2, x1:x2]
            
            if image_crop.size == 0:
                continue
            
            # Keypoint detection (birden fazla yöntem)
            corner_keypoints = self.keypoint_detector.detect_corner_keypoints(image_crop, (x1, y1, x2, y2))
            sift_keypoints = self.keypoint_detector.detect_sift_keypoints(image_crop, (x1, y1, x2, y2))
            geometric_keypoints = self.keypoint_detector.detect_geometric_keypoints(image_crop, (x1, y1, x2, y2))
            
            # Keypoint'leri birleştir ve filtrele
            all_keypoints = corner_keypoints + sift_keypoints + geometric_keypoints
            filtered_keypoints = self._filter_keypoints(all_keypoints)
            
            if len(filtered_keypoints) == 0:
                continue
            
            # 3D pose estimation
            position, rotation = self.pose_estimator.estimate_pose_from_keypoints(
                filtered_keypoints, (x1, y1, x2, y2)
            )
            
            # Object3DPose oluştur
            object_pose = Object3DPose(
                position=position,
                rotation=rotation,
                keypoints=filtered_keypoints,
                bbox=(x1, y1, x2, y2),
                timestamp=datetime.now().timestamp(),
                object_id=self.object_counter
            )
            
            # Motion tracking'e ekle
            self.motion_tracker.add_object_pose(object_pose)
            object_poses.append(object_pose)
            
            self.object_counter += 1
        
        return object_poses
    
    def _filter_keypoints(self, keypoints: List[KeyPoint3D], max_keypoints: int = 20) -> List[KeyPoint3D]:
        """Keypoint'leri filtrele ve optimize et"""
        if len(keypoints) <= max_keypoints:
            return keypoints
        
        # Confidence'a göre sırala
        sorted_keypoints = sorted(keypoints, key=lambda kp: kp.confidence, reverse=True)
        
        # Clustering ile yakın keypoint'leri birleştir
        if len(sorted_keypoints) > max_keypoints:
            positions = np.array([(kp.x, kp.y) for kp in sorted_keypoints])
            clustering = DBSCAN(eps=10, min_samples=1).fit(positions)
            
            # Her cluster'dan en iyi keypoint'i seç
            unique_labels = set(clustering.labels_)
            filtered = []
            
            for label in unique_labels:
                cluster_indices = np.where(clustering.labels_ == label)[0]
                cluster_keypoints = [sorted_keypoints[i] for i in cluster_indices]
                best_keypoint = max(cluster_keypoints, key=lambda kp: kp.confidence)
                filtered.append(best_keypoint)
                
                if len(filtered) >= max_keypoints:
                    break
            
            return filtered
        
        return sorted_keypoints[:max_keypoints]
    
    def generate_comprehensive_report(self, object_poses: List[Object3DPose], roi_bbox: Tuple[int, int, int, int]) -> Dict:
        """Kapsamlı 3D tracking raporu"""
        report = {
            'timestamp': datetime.now().isoformat(),
            'roi_bbox': roi_bbox,
            'total_objects': len(object_poses),
            'objects': []
        }
        
        for pose in object_poses:
            motion_vector = self.motion_tracker.calculate_motion_vector(pose.object_id)
            rotation_change = self.motion_tracker.calculate_rotation_change(pose.object_id)
            predicted_position = self.motion_tracker.predict_next_position(pose.object_id)
            
            object_data = {
                'object_id': pose.object_id,
                'current_pose': pose.to_dict(),
                'motion_analysis': {
                    'motion_vector': motion_vector.tolist() if motion_vector is not None else None,
                    'rotation_change': rotation_change.tolist() if rotation_change is not None else None,
                    'predicted_next_position': predicted_position.tolist() if predicted_position is not None else None,
                    'motion_magnitude': float(np.linalg.norm(motion_vector)) if motion_vector is not None else 0.0
                },
                'keypoint_analysis': {
                    'total_keypoints': len(pose.keypoints),
                    'avg_confidence': float(np.mean([kp.confidence for kp in pose.keypoints])),
                    'keypoint_distribution': self._analyze_keypoint_distribution(pose.keypoints, pose.bbox)
                }
            }
            
            report['objects'].append(object_data)
        
        return report
    
    def _analyze_keypoint_distribution(self, keypoints: List[KeyPoint3D], bbox: Tuple[int, int, int, int]) -> Dict:
        """Keypoint dağılımı analizi"""
        if not keypoints:
            return {}
        
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        
        # Normalizasyon
        normalized_points = []
        for kp in keypoints:
            norm_x = (kp.x - x1) / width if width > 0 else 0
            norm_y = (kp.y - y1) / height if height > 0 else 0
            normalized_points.append((norm_x, norm_y))
        
        # Dağılım analizi
        x_coords = [p[0] for p in normalized_points]
        y_coords = [p[1] for p in normalized_points]
        
        return {
            'x_spread': float(np.std(x_coords)),
            'y_spread': float(np.std(y_coords)),
            'center_of_mass': [float(np.mean(x_coords)), float(np.mean(y_coords))],
            'coverage_area': float(len(keypoints) / (width * height)) if width * height > 0 else 0
        }
    
    def save_results(self, image: np.ndarray, object_poses: List[Object3DPose], 
                    roi_bbox: Tuple[int, int, int, int], filename_prefix: str = "3d_tracking"):
        """Sonuçları kaydetme"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Görselleştirme
        self.visualizer.visualize_3d_scene(object_poses, roi_bbox)
        self.visualizer.visualize_motion_tracking(self.motion_tracker)
        self.visualizer.visualize_keypoints_2d(image, object_poses)
        
        # Görselleştirmeyi kaydet
        viz_path = os.path.join(self.output_dir, f"{filename_prefix}_visualization_{timestamp}.png")
        self.visualizer.save_visualization(viz_path)
        
        # JSON raporu kaydet
        report = self.generate_comprehensive_report(object_poses, roi_bbox)
        report_path = os.path.join(self.output_dir, f"{filename_prefix}_report_{timestamp}.json")
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        return viz_path, report_path


if __name__ == "__main__":
    # Test için basit kullanım örneği
    tracker = KeyPoint3DTracker()
    print("3D Keypoint Tracker sistemi hazır!")
    print(f"Çıktı klasörü: {tracker.output_dir}")

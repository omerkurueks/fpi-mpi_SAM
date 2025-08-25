"""
Motion Tracking Configuration
Bu dosya motion tracking parametrelerini ve kalibrasyonunu içerir.
"""

import json
import numpy as np
from typing import Dict, Any


class MotionTrackingConfig:
    """Motion tracking konfigürasyon sınıfı"""
    
    def __init__(self):
        # Hareket tespit eşikleri
        self.motion_threshold = 10.0  # piksel
        self.rotation_threshold = 0.15  # radyan (~8.5 derece)
        self.pickup_threshold = 15.0  # Z ekseni hareket (piksel)
        self.drop_threshold = -15.0  # Z ekseni hareket (piksel)
        
        # Tracking parametreleri
        self.max_history = 30  # Frame
        self.confidence_threshold = 0.5
        self.matching_distance_threshold = 50.0  # piksel
        
        # Motion event filtreleme
        self.min_event_duration = 3  # Frame
        self.max_event_gap = 5  # Frame
        
        # Kalibreasyon parametreleri
        self.camera_matrix = np.array([
            [800, 0, 320],  # fx, 0, cx
            [0, 800, 240],  # 0, fy, cy
            [0, 0, 1]       # 0, 0, 1
        ], dtype=np.float32)
        
        self.distortion_coeffs = np.zeros((4, 1), dtype=np.float32)
        
        # ROI ve çevre parametreleri
        self.default_roi = [235, 1010, 780, 1241]
        self.roi_margin = 50  # ROI genişletme
        
        # Performance parametreleri
        self.max_fps = 15
        self.processing_threads = 2
        self.queue_size = 5
        
        # Görselleştirme ayarları
        self.visualization = {
            'show_keypoints': True,
            'show_bbox': True,
            'show_motion_vectors': True,
            'show_rotation_indicators': True,
            'overlay_transparency': 0.7,
            'colors': {
                'normal_object': (0, 255, 0),      # Yeşil
                'manipulated_object': (0, 255, 255), # Sarı
                'pickup_event': (0, 255, 0),       # Yeşil
                'drop_event': (0, 0, 255),         # Kırmızı
                'rotate_event': (255, 0, 255),     # Magenta
                'move_event': (255, 255, 0)        # Cyan
            }
        }
        
        # Alert ayarları
        self.alerts = {
            'enable_audio': False,
            'enable_notifications': True,
            'pickup_alert': True,
            'unauthorized_movement': True,
            'object_theft_detection': True,
            'alert_cooldown': 5.0  # saniye
        }
        
        # Logging ayarları
        self.logging = {
            'save_motion_events': True,
            'save_session_reports': True,
            'save_debug_frames': False,
            'log_level': 'INFO'  # DEBUG, INFO, WARNING, ERROR
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """Konfigürasyonu dictionary'e çevir"""
        return {
            'motion_tracking': {
                'motion_threshold': self.motion_threshold,
                'rotation_threshold': self.rotation_threshold,
                'pickup_threshold': self.pickup_threshold,
                'drop_threshold': self.drop_threshold,
                'max_history': self.max_history,
                'confidence_threshold': self.confidence_threshold,
                'matching_distance_threshold': self.matching_distance_threshold,
                'min_event_duration': self.min_event_duration,
                'max_event_gap': self.max_event_gap
            },
            'camera_calibration': {
                'camera_matrix': self.camera_matrix.tolist(),
                'distortion_coeffs': self.distortion_coeffs.tolist()
            },
            'roi_settings': {
                'default_roi': self.default_roi,
                'roi_margin': self.roi_margin
            },
            'performance': {
                'max_fps': self.max_fps,
                'processing_threads': self.processing_threads,
                'queue_size': self.queue_size
            },
            'visualization': self.visualization,
            'alerts': self.alerts,
            'logging': self.logging
        }
    
    def save_to_file(self, filepath: str):
        """Konfigürasyonu dosyaya kaydet"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    def load_from_file(self, filepath: str):
        """Konfigürasyonu dosyadan yükle"""
        with open(filepath, 'r', encoding='utf-8') as f:
            config_data = json.load(f)
        
        # Motion tracking ayarları
        mt_config = config_data.get('motion_tracking', {})
        self.motion_threshold = mt_config.get('motion_threshold', self.motion_threshold)
        self.rotation_threshold = mt_config.get('rotation_threshold', self.rotation_threshold)
        self.pickup_threshold = mt_config.get('pickup_threshold', self.pickup_threshold)
        self.drop_threshold = mt_config.get('drop_threshold', self.drop_threshold)
        self.max_history = mt_config.get('max_history', self.max_history)
        self.confidence_threshold = mt_config.get('confidence_threshold', self.confidence_threshold)
        self.matching_distance_threshold = mt_config.get('matching_distance_threshold', self.matching_distance_threshold)
        self.min_event_duration = mt_config.get('min_event_duration', self.min_event_duration)
        self.max_event_gap = mt_config.get('max_event_gap', self.max_event_gap)
        
        # Kamera kalibrasyonu
        cam_config = config_data.get('camera_calibration', {})
        if 'camera_matrix' in cam_config:
            self.camera_matrix = np.array(cam_config['camera_matrix'], dtype=np.float32)
        if 'distortion_coeffs' in cam_config:
            self.distortion_coeffs = np.array(cam_config['distortion_coeffs'], dtype=np.float32)
        
        # ROI ayarları
        roi_config = config_data.get('roi_settings', {})
        self.default_roi = roi_config.get('default_roi', self.default_roi)
        self.roi_margin = roi_config.get('roi_margin', self.roi_margin)
        
        # Performance ayarları
        perf_config = config_data.get('performance', {})
        self.max_fps = perf_config.get('max_fps', self.max_fps)
        self.processing_threads = perf_config.get('processing_threads', self.processing_threads)
        self.queue_size = perf_config.get('queue_size', self.queue_size)
        
        # Görselleştirme ayarları
        if 'visualization' in config_data:
            self.visualization.update(config_data['visualization'])
        
        # Alert ayarları
        if 'alerts' in config_data:
            self.alerts.update(config_data['alerts'])
        
        # Logging ayarları
        if 'logging' in config_data:
            self.logging.update(config_data['logging'])
    
    def get_motion_sensitivity(self) -> str:
        """Hareket hassasiyeti seviyesini al"""
        if self.motion_threshold <= 5:
            return "Very High"
        elif self.motion_threshold <= 10:
            return "High"
        elif self.motion_threshold <= 20:
            return "Medium"
        elif self.motion_threshold <= 35:
            return "Low"
        else:
            return "Very Low"
    
    def set_motion_sensitivity(self, level: str):
        """Hareket hassasiyeti seviyesini ayarla"""
        sensitivity_map = {
            "very_high": 3.0,
            "high": 8.0,
            "medium": 15.0,
            "low": 25.0,
            "very_low": 40.0
        }
        
        level_lower = level.lower().replace(" ", "_")
        if level_lower in sensitivity_map:
            self.motion_threshold = sensitivity_map[level_lower]
            # Rotation threshold'u da orantılı olarak ayarla
            self.rotation_threshold = self.motion_threshold * 0.01
    
    def calibrate_camera(self, camera_matrix: np.ndarray = None, 
                        distortion_coeffs: np.ndarray = None):
        """Kamera kalibrasyonu ayarla"""
        if camera_matrix is not None:
            self.camera_matrix = camera_matrix.astype(np.float32)
        
        if distortion_coeffs is not None:
            self.distortion_coeffs = distortion_coeffs.astype(np.float32)
    
    def optimize_for_rtsp(self, rtsp_fps: int = 25, rtsp_resolution: tuple = (1920, 1080)):
        """RTSP için optimize et"""
        # FPS optimizasyonu
        self.max_fps = min(rtsp_fps, 20)  # Max 20 FPS processing
        
        # Resolution'a göre threshold ayarlama
        width, height = rtsp_resolution
        base_resolution = 1920 * 1080
        current_resolution = width * height
        
        scale_factor = (current_resolution / base_resolution) ** 0.5
        
        self.motion_threshold *= scale_factor
        self.pickup_threshold *= scale_factor
        self.drop_threshold *= scale_factor
        self.matching_distance_threshold *= scale_factor
        
        # ROI'yi resolution'a göre ayarla
        if width != 1080 or height != 1440:  # Mevcut ROI farklı resolution için
            roi_scale_x = width / 1080
            roi_scale_y = height / 1440
            
            self.default_roi = [
                int(self.default_roi[0] * roi_scale_x),
                int(self.default_roi[1] * roi_scale_y),
                int(self.default_roi[2] * roi_scale_x),
                int(self.default_roi[3] * roi_scale_y)
            ]
    
    def print_config_summary(self):
        """Konfigürasyon özetini yazdır"""
        print("🔧 Motion Tracking Konfigürasyonu")
        print("=" * 50)
        print(f"📐 Hareket Eşiği: {self.motion_threshold:.1f} piksel")
        print(f"🔄 Rotasyon Eşiği: {self.rotation_threshold:.3f} radyan ({np.degrees(self.rotation_threshold):.1f}°)")
        print(f"⬆️ Pickup Eşiği: {self.pickup_threshold:.1f} piksel")
        print(f"⬇️ Drop Eşiği: {self.drop_threshold:.1f} piksel")
        print(f"🎯 Hassasiyet: {self.get_motion_sensitivity()}")
        print(f"📊 Max Geçmiş: {self.max_history} frame")
        print(f"⚡ Max FPS: {self.max_fps}")
        print(f"🎨 Görselleştirme: {'Aktif' if self.visualization['show_keypoints'] else 'Pasif'}")
        print(f"🔔 Alertler: {'Aktif' if self.alerts['enable_notifications'] else 'Pasif'}")
        print("=" * 50)


# Varsayılan konfigürasyon oluştur
def create_default_config(filepath: str = "config/motion_tracking_config.json"):
    """Varsayılan konfigürasyonu oluştur"""
    import os
    
    # Config klasörü oluştur
    config_dir = os.path.dirname(filepath)
    if config_dir and not os.path.exists(config_dir):
        os.makedirs(config_dir)
    
    # Varsayılan konfigürasyon
    config = MotionTrackingConfig()
    config.save_to_file(filepath)
    
    print(f"✅ Varsayılan konfigürasyon oluşturuldu: {filepath}")
    return config


# RTSP profilleri
RTSP_PROFILES = {
    "hikvision_default": {
        "url_format": "rtsp://{username}:{password}@{ip}:{port}/Streaming/Channels/101",
        "default_port": 554,
        "recommended_settings": {
            "motion_threshold": 12.0,
            "max_fps": 15,
            "processing_threads": 2
        }
    },
    "dahua_default": {
        "url_format": "rtsp://{username}:{password}@{ip}:{port}/cam/realmonitor?channel=1&subtype=0",
        "default_port": 554,
        "recommended_settings": {
            "motion_threshold": 10.0,
            "max_fps": 20,
            "processing_threads": 2
        }
    },
    "axis_default": {
        "url_format": "rtsp://{username}:{password}@{ip}:{port}/axis-media/media.amp",
        "default_port": 554,
        "recommended_settings": {
            "motion_threshold": 8.0,
            "max_fps": 25,
            "processing_threads": 3
        }
    },
    "generic_rtsp": {
        "url_format": "rtsp://{username}:{password}@{ip}:{port}/{stream_path}",
        "default_port": 554,
        "recommended_settings": {
            "motion_threshold": 15.0,
            "max_fps": 15,
            "processing_threads": 2
        }
    }
}


def get_rtsp_profile(camera_brand: str = "generic") -> dict:
    """RTSP profil bilgisi al"""
    brand_lower = camera_brand.lower()
    
    for profile_name, profile_data in RTSP_PROFILES.items():
        if brand_lower in profile_name:
            return profile_data
    
    return RTSP_PROFILES["generic_rtsp"]


def generate_rtsp_url(ip: str, username: str = "admin", password: str = "admin", 
                     port: int = 554, camera_brand: str = "generic", 
                     stream_path: str = "live") -> str:
    """RTSP URL'i oluştur"""
    profile = get_rtsp_profile(camera_brand)
    
    if camera_brand.lower() == "generic":
        url = profile["url_format"].format(
            username=username, password=password, 
            ip=ip, port=port, stream_path=stream_path
        )
    else:
        url = profile["url_format"].format(
            username=username, password=password, 
            ip=ip, port=port
        )
    
    return url


if __name__ == "__main__":
    # Test konfigürasyonu
    print("🧪 Motion Tracking Konfigürasyon Testi")
    print("=" * 50)
    
    # Varsayılan konfigürasyon oluştur
    config = create_default_config("config/motion_tracking_config.json")
    config.print_config_summary()
    
    # RTSP profil testi
    print("\\n📡 RTSP Profil Testi")
    print("-" * 30)
    
    test_cameras = [
        ("192.168.1.100", "admin", "12345", "hikvision"),
        ("192.168.1.101", "root", "admin", "dahua"),
        ("192.168.1.102", "admin", "password", "axis")
    ]
    
    for ip, username, password, brand in test_cameras:
        url = generate_rtsp_url(ip, username, password, camera_brand=brand)
        print(f"{brand.title()}: {url}")
    
    print("\\n✅ Konfigürasyon testi tamamlandı!")

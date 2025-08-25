"""
RTSP Direct 3D Metal Detection and Motion Analysis
IP kamera üzerinden direkt real-time metal tespit ve hareket analizi
"""

import cv2
import numpy as np
import torch
from datetime import datetime
import json
import os
import time
import threading
import queue
from typing import Optional, List, Tuple, Dict
from dataclasses import dataclass
import matplotlib.pyplot as plt

from keypoint_3d_tracker import KeyPoint3DTracker, Object3DPose, KeyPoint3D
from main_3d_enhanced import Enhanced3DMetalDetector


@dataclass
class MotionEvent:
    """Hareket olayı sınıfı"""
    event_type: str  # "pickup", "rotate", "move", "drop"
    timestamp: float
    object_id: int
    position_before: np.ndarray
    position_after: np.ndarray
    motion_magnitude: float
    confidence: float

    def to_dict(self):
        return {
            'event_type': self.event_type,
            'timestamp': self.timestamp,
            'object_id': self.object_id,
            'position_before': self.position_before.tolist(),
            'position_after': self.position_after.tolist(),
            'motion_magnitude': float(self.motion_magnitude),
            'confidence': float(self.confidence)
        }


class SimpleMotionAnalyzer:
    """Basitleştirilmiş hareket analizi"""
    
    def __init__(self, motion_threshold: float = 15.0):
        self.motion_threshold = motion_threshold
        self.motion_events: List[MotionEvent] = []
        self.last_positions: Dict[int, np.ndarray] = {}
        
    def analyze_motion(self, current_poses: List[Object3DPose]) -> List[MotionEvent]:
        """Hareket analizi yap"""
        events = []
        
        for pose in current_poses:
            obj_id = pose.object_id
            current_pos = pose.position
            
            if obj_id in self.last_positions:
                prev_pos = self.last_positions[obj_id]
                motion_vector = current_pos - prev_pos
                motion_magnitude = np.linalg.norm(motion_vector)
                
                if motion_magnitude > self.motion_threshold:
                    # Hareket türünü belirle
                    if motion_vector[2] > 10:  # Z ekseni - yukarı
                        event_type = "pickup"
                    elif motion_vector[2] < -10:  # Z ekseni - aşağı
                        event_type = "drop"
                    else:
                        event_type = "move"
                    
                    event = MotionEvent(
                        event_type=event_type,
                        timestamp=time.time(),
                        object_id=obj_id,
                        position_before=prev_pos,
                        position_after=current_pos,
                        motion_magnitude=motion_magnitude,
                        confidence=0.8
                    )
                    
                    events.append(event)
                    self.motion_events.append(event)
            
            # Pozisyonu güncelle
            self.last_positions[obj_id] = current_pos.copy()
        
        return events


class RTSPDirectTracker:
    """RTSP Direct 3D Tracking System"""
    
    def __init__(self, rtsp_url: str = "rtsp://admin:HeysemAI246@192.168.150.59"):
        """
        Args:
            rtsp_url: IP kamera RTSP URL'i
        """
        self.rtsp_url = rtsp_url
        self.output_dir = "output/rtsp_direct_tracking"
        os.makedirs(self.output_dir, exist_ok=True)
        
        print("🚀 RTSP Direct Tracker başlatılıyor...")
        
        # Core sistemler
        self.detector = Enhanced3DMetalDetector()
        self.motion_analyzer = SimpleMotionAnalyzer()
        
        # Tracking state
        self.is_running = False
        self.frame_count = 0
        self.current_fps = 0
        self.last_fps_time = time.time()
        
        # ROI - Frame boyutuna göre otomatik ayarlanacak
        self.roi_bbox = None
        
        # Analytics
        self.session_stats = {
            'start_time': time.time(),
            'total_frames': 0,
            'total_detections': 0,
            'motion_events': 0,
            'pickup_events': 0
        }
        
        print("✅ RTSP Direct sistem hazır!")
    
    def start_tracking(self):
        """RTSP tracking başlat"""
        print(f"📡 IP kamera bağlantısı kuruluyor...")
        print(f"🔗 RTSP URL: {self.rtsp_url}")
        
        # RTSP bağlantısı
        cap = cv2.VideoCapture(self.rtsp_url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Latency azalt
        
        if not cap.isOpened():
            print(f"❌ RTSP bağlantısı kurulamadı!")
            print("🔧 Kontrol edilecekler:")
            print("   - IP adresi doğru mu?")
            print("   - Kullanıcı adı/şifre doğru mu?")
            print("   - Kamera açık mı?")
            print("   - Ağ bağlantısı var mı?")
            return
        
        print("✅ RTSP bağlantısı başarılı!")
        
        # İlk frame ile ROI ayarla
        ret, first_frame = cap.read()
        if ret:
            self._setup_automatic_roi(first_frame)
            print(f"🎯 ROI otomatik ayarlandı: {self.roi_bbox}")
        
        print("\n📋 RTSP Kontroller:")
        print("   'q' - Çıkış")
        print("   's' - Frame kaydet")
        print("   'r' - ROI yeniden ayarla")
        print("   'a' - Analiz raporu")
        print("   'c' - Clear tracking data")
        
        try:
            self.is_running = True
            self.session_stats['start_time'] = time.time()
            
            while self.is_running:
                ret, frame = cap.read()
                if not ret:
                    print("⚠️ Frame alınamadı, yeniden bağlanıyor...")
                    time.sleep(1)
                    continue
                
                self.frame_count += 1
                self.session_stats['total_frames'] += 1
                
                # Frame processing
                processed_frame = self._process_frame(frame)
                
                # Display
                cv2.imshow('RTSP Direct 3D Metal Tracking', processed_frame)
                
                # Keyboard control
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self._save_frame(processed_frame)
                elif key == ord('r'):
                    self._setup_manual_roi(frame)
                elif key == ord('a'):
                    self._print_analytics()
                elif key == ord('c'):
                    self._clear_tracking_data()
                
                # FPS update
                self._update_fps()
                
        except KeyboardInterrupt:
            print("\n⏹️ Kullanıcı tarafından durduruldu!")
            
        finally:
            self.is_running = False
            cap.release()
            cv2.destroyAllWindows()
            self._save_final_report()
            print("✅ RTSP tracking tamamlandı!")
    
    def _setup_automatic_roi(self, frame):
        """Otomatik ROI ayarlama"""
        h, w = frame.shape[:2]
        
        # Frame'in ortasında %60'lık alan
        margin_x = int(w * 0.2)
        margin_y = int(h * 0.2)
        
        self.roi_bbox = [margin_x, margin_y, w - margin_x, h - margin_y]
    
    def _setup_manual_roi(self, frame):
        """Manuel ROI seçimi"""
        print("🎯 Yeni ROI seçmek için mouse ile alan çizin...")
        roi = cv2.selectROI("ROI Selection", frame, False)
        cv2.destroyWindow("ROI Selection")
        
        if roi[2] > 0 and roi[3] > 0:  # Valid ROI
            self.roi_bbox = [int(roi[0]), int(roi[1]), 
                           int(roi[0] + roi[2]), int(roi[1] + roi[3])]
            print(f"✅ Yeni ROI: {self.roi_bbox}")
    
    def _process_frame(self, frame):
        """Frame işleme - 3D tracking ve motion analysis"""
        processed_frame = frame.copy()
        
        try:
            # Object detection
            detections = self._detect_objects(frame)
            
            if detections is not None and len(detections) > 0:
                # 3D tracking
                object_poses = self.detector.tracker_3d.process_detections(
                    frame, detections, self.roi_bbox
                )
                
                if object_poses:
                    self.session_stats['total_detections'] += len(object_poses)
                    
                    # Motion analysis
                    motion_events = self.motion_analyzer.analyze_motion(object_poses)
                    if motion_events:
                        self.session_stats['motion_events'] += len(motion_events)
                        for event in motion_events:
                            if event.event_type == "pickup":
                                self.session_stats['pickup_events'] += 1
                    
                    # Visualization
                    self._draw_results(processed_frame, object_poses, motion_events)
            
            # ROI çiz
            self._draw_roi(processed_frame)
            
            # Overlay bilgileri
            self._add_overlay_info(processed_frame)
            
        except Exception as e:
            print(f"⚠️ Frame processing error: {e}")
            # Sadece ROI ve overlay bilgilerini çiz
            self._draw_roi(processed_frame)
            self._add_overlay_info(processed_frame)
        
        return processed_frame
    
    def _detect_objects(self, frame):
        """Metal nesne tespiti"""
        try:
            from PIL import Image
            import supervision as sv
            
            # PIL Image'e dönüştür
            pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            # Metal detection
            results = self.detector.model.predict(pil_frame, conf=0.1, verbose=False)
            
            if len(results) == 0:
                return sv.Detections.empty()
            
            detections = sv.Detections.from_ultralytics(results[0])
            
            # ROI filtresi
            if self.roi_bbox:
                roi_detections = self.detector.filter_detections_by_roi(detections, self.roi_bbox)
                return roi_detections
            
            return detections
            
        except Exception as e:
            print(f"⚠️ Detection error: {e}")
            import supervision as sv
            return sv.Detections.empty()
    
    def _draw_results(self, frame, object_poses, motion_events):
        """Sonuçları çiz"""
        # 3D poses
        for pose in object_poses:
            self._draw_3d_pose(frame, pose)
        
        # Motion events
        for event in motion_events:
            self._draw_motion_event(frame, event, object_poses)
    
    def _draw_3d_pose(self, frame, pose):
        """3D pose çiz"""
        bbox_x1, bbox_y1, bbox_x2, bbox_y2 = pose.bbox
        
        # Bbox
        cv2.rectangle(frame, (bbox_x1, bbox_y1), (bbox_x2, bbox_y2), (0, 255, 0), 2)
        
        # Keypoints
        for kp in pose.keypoints:
            size = max(2, int(kp.confidence * 6))
            cv2.circle(frame, (int(kp.x), int(kp.y)), size, (0, 255, 255), -1)
        
        # 3D bilgileri
        pos_text = f"3D: ({pose.position[0]:.0f},{pose.position[1]:.0f},{pose.position[2]:.0f})"
        cv2.putText(frame, pos_text, (bbox_x1, bbox_y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        kp_text = f"Keypoints: {len(pose.keypoints)}"
        cv2.putText(frame, kp_text, (bbox_x1, bbox_y2+20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    def _draw_motion_event(self, frame, event, object_poses):
        """Motion event çiz"""
        # İlgili nesneyi bul
        target_pose = None
        for pose in object_poses:
            if pose.object_id == event.object_id:
                target_pose = pose
                break
        
        if target_pose is None:
            return
        
        bbox_x1, bbox_y1, bbox_x2, bbox_y2 = target_pose.bbox
        center_x = (bbox_x1 + bbox_x2) // 2
        center_y = (bbox_y1 + bbox_y2) // 2
        
        # Event gösterimi
        if event.event_type == "pickup":
            cv2.arrowedLine(frame, (center_x, center_y), (center_x, center_y-40), (0, 255, 0), 3)
            cv2.putText(frame, "PICKUP!", (center_x-30, center_y-50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        elif event.event_type == "drop":
            cv2.arrowedLine(frame, (center_x, center_y), (center_x, center_y+40), (0, 0, 255), 3)
            cv2.putText(frame, "DROP!", (center_x-25, center_y+60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        elif event.event_type == "move":
            cv2.putText(frame, "MOVE!", (center_x-25, center_y+30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    def _draw_roi(self, frame):
        """ROI çiz"""
        if self.roi_bbox:
            x1, y1, x2, y2 = self.roi_bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, f"ROI: {x2-x1}x{y2-y1}", 
                       (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    def _add_overlay_info(self, frame):
        """Overlay bilgileri ekle"""
        # FPS
        cv2.putText(frame, f"FPS: {self.current_fps:.1f}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Frame sayısı
        cv2.putText(frame, f"Frame: {self.frame_count}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Detections
        cv2.putText(frame, f"Total Detections: {self.session_stats['total_detections']}", 
                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Motion events
        cv2.putText(frame, f"Motion Events: {self.session_stats['motion_events']}", 
                   (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Pickup events
        cv2.putText(frame, f"Pickups: {self.session_stats['pickup_events']}", 
                   (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Timestamp
        timestamp = datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, timestamp, 
                   (frame.shape[1]-100, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # RTSP status
        cv2.putText(frame, "RTSP LIVE", 
                   (frame.shape[1]-100, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    def _update_fps(self):
        """FPS güncelle"""
        current_time = time.time()
        if current_time - self.last_fps_time >= 1.0:
            self.current_fps = self.frame_count / (current_time - self.last_fps_time)
            self.last_fps_time = current_time
            self.frame_count = 0
    
    def _save_frame(self, frame):
        """Frame kaydet"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"rtsp_frame_{timestamp}.jpg"
        filepath = os.path.join(self.output_dir, filename)
        cv2.imwrite(filepath, frame)
        print(f"📷 Frame kaydedildi: {filename}")
    
    def _clear_tracking_data(self):
        """Tracking verilerini temizle"""
        self.motion_analyzer.motion_events.clear()
        self.motion_analyzer.last_positions.clear()
        print("🗑️ Tracking verileri temizlendi!")
    
    def _print_analytics(self):
        """Anlık analiz raporu"""
        session_time = time.time() - self.session_stats['start_time']
        
        print("\n" + "="*50)
        print("📊 RTSP DIRECT TRACKING ANALİZİ")
        print("="*50)
        print(f"🔗 RTSP URL: {self.rtsp_url}")
        print(f"⏱️ Session süresi: {session_time:.1f} saniye")
        print(f"📹 Toplam frame: {self.session_stats['total_frames']}")
        print(f"🎯 Ortalama FPS: {self.session_stats['total_frames']/session_time:.1f}")
        print(f"🔍 Toplam tespit: {self.session_stats['total_detections']}")
        print(f"🚀 Motion events: {self.session_stats['motion_events']}")
        print(f"📦 Pickup events: {self.session_stats['pickup_events']}")
        print("="*50)
    
    def _save_final_report(self):
        """Final rapor kaydet"""
        session_time = time.time() - self.session_stats['start_time']
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        report = {
            "session_info": {
                "rtsp_url": self.rtsp_url,
                "start_time": datetime.fromtimestamp(self.session_stats['start_time']).isoformat(),
                "end_time": datetime.now().isoformat(),
                "duration_seconds": session_time,
                "roi_bbox": self.roi_bbox
            },
            "statistics": {
                "total_frames": self.session_stats['total_frames'],
                "average_fps": self.session_stats['total_frames'] / session_time if session_time > 0 else 0,
                "total_detections": self.session_stats['total_detections'],
                "motion_events": self.session_stats['motion_events'],
                "pickup_events": self.session_stats['pickup_events']
            },
            "motion_events": [event.to_dict() for event in self.motion_analyzer.motion_events]
        }
        
        report_path = os.path.join(self.output_dir, f"rtsp_direct_report_{timestamp}.json")
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"📊 Final rapor kaydedildi: {report_path}")


def main():
    """Ana fonksiyon - Direkt RTSP tracking"""
    print("📡 RTSP Direct 3D Metal Detection")
    print("=" * 50)
    print("🔗 IP Kamera: 192.168.150.59")
    print("👤 Kullanıcı: admin")
    print("🔑 Şifre: HeysemAI246")
    print("=" * 50)
    
    # RTSP URL
    rtsp_url = "rtsp://admin:HeysemAI246@192.168.150.59"
    
    # Tracker başlat
    tracker = RTSPDirectTracker(rtsp_url=rtsp_url)
    tracker.start_tracking()


if __name__ == "__main__":
    main()

"""
RTSP Real-time 3D Metal Detection and Motion Analysis
Bu modül RTSP kamera üzerinden anlık görüntülerde metal nesnelerin
pozisyon ve rotasyon hareketlerini real-time analiz eder.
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
    rotation_before: np.ndarray
    rotation_after: np.ndarray
    motion_magnitude: float
    rotation_magnitude: float
    confidence: float

    def to_dict(self):
        return {
            'event_type': self.event_type,
            'timestamp': self.timestamp,
            'object_id': self.object_id,
            'position_before': self.position_before.tolist(),
            'position_after': self.position_after.tolist(),
            'rotation_before': self.rotation_before.tolist(),
            'rotation_after': self.rotation_after.tolist(),
            'motion_magnitude': float(self.motion_magnitude),
            'rotation_magnitude': float(self.rotation_magnitude),
            'confidence': float(self.confidence)
        }


class MotionAnalyzer:
    """Hareket analizi sistemi"""
    
    def __init__(self, motion_threshold: float = 5.0, rotation_threshold: float = 0.1):
        self.motion_threshold = motion_threshold  # piksel
        self.rotation_threshold = rotation_threshold  # radyan
        self.motion_events: List[MotionEvent] = []
        self.object_states: Dict[int, dict] = {}
        
    def analyze_motion(self, current_poses: List[Object3DPose], 
                      previous_poses: List[Object3DPose]) -> List[MotionEvent]:
        """Hareket analizi yap"""
        events = []
        
        # Mevcut ve önceki pose'ları eşleştir
        pose_pairs = self._match_poses(current_poses, previous_poses)
        
        for current_pose, previous_pose in pose_pairs:
            if current_pose is None or previous_pose is None:
                continue
                
            # Hareket büyüklüğü hesapla
            motion_vector = current_pose.position - previous_pose.position
            motion_magnitude = np.linalg.norm(motion_vector)
            
            # Rotasyon değişimi hesapla
            rotation_diff = current_pose.rotation - previous_pose.rotation
            rotation_magnitude = np.linalg.norm(rotation_diff)
            
            # Hareket türünü belirle
            event_type = self._classify_motion(
                motion_magnitude, rotation_magnitude, 
                current_pose, previous_pose
            )
            
            if event_type:
                event = MotionEvent(
                    event_type=event_type,
                    timestamp=current_pose.timestamp,
                    object_id=current_pose.object_id,
                    position_before=previous_pose.position,
                    position_after=current_pose.position,
                    rotation_before=previous_pose.rotation,
                    rotation_after=current_pose.rotation,
                    motion_magnitude=motion_magnitude,
                    rotation_magnitude=rotation_magnitude,
                    confidence=self._calculate_confidence(current_pose, previous_pose)
                )
                
                events.append(event)
                self.motion_events.append(event)
                
                # Nesne durumunu güncelle
                self._update_object_state(current_pose.object_id, event)
        
        return events
    
    def _match_poses(self, current_poses: List[Object3DPose], 
                    previous_poses: List[Object3DPose]) -> List[Tuple[Optional[Object3DPose], Optional[Object3DPose]]]:
        """Pose'ları eşleştir"""
        pairs = []
        
        # Basit distance-based matching
        for current in current_poses:
            best_match = None
            min_distance = float('inf')
            
            for previous in previous_poses:
                if previous.object_id == current.object_id:
                    # Aynı ID'li nesne bulundu
                    best_match = previous
                    break
                else:
                    # Pozisyon benzerliğine göre eşleştir
                    distance = np.linalg.norm(current.position - previous.position)
                    if distance < min_distance and distance < 50:  # 50 piksel threshold
                        min_distance = distance
                        best_match = previous
            
            pairs.append((current, best_match))
        
        return pairs
    
    def _classify_motion(self, motion_magnitude: float, rotation_magnitude: float,
                        current_pose: Object3DPose, previous_pose: Object3DPose) -> Optional[str]:
        """Hareket türünü sınıflandır"""
        
        # Pickup detection (nesne yukarı hareket)
        if motion_magnitude > self.motion_threshold:
            z_movement = current_pose.position[2] - previous_pose.position[2]
            if z_movement > 10:  # Yukarı hareket
                return "pickup"
            elif z_movement < -10:  # Aşağı hareket
                return "drop"
            else:
                return "move"
        
        # Rotation detection (döndürme)
        if rotation_magnitude > self.rotation_threshold:
            return "rotate"
        
        return None
    
    def _calculate_confidence(self, current_pose: Object3DPose, previous_pose: Object3DPose) -> float:
        """Güven skoru hesapla"""
        # Keypoint sayısı ve kalitesine göre
        current_kp_confidence = np.mean([kp.confidence for kp in current_pose.keypoints])
        previous_kp_confidence = np.mean([kp.confidence for kp in previous_pose.keypoints])
        
        avg_confidence = (current_kp_confidence + previous_kp_confidence) / 2
        
        # Keypoint sayısı faktörü
        kp_count_factor = min(len(current_pose.keypoints), len(previous_pose.keypoints)) / 20
        
        return min(avg_confidence * kp_count_factor, 1.0)
    
    def _update_object_state(self, object_id: int, event: MotionEvent):
        """Nesne durumunu güncelle"""
        if object_id not in self.object_states:
            self.object_states[object_id] = {
                'last_pickup': None,
                'last_drop': None,
                'total_movements': 0,
                'total_rotations': 0,
                'is_being_manipulated': False
            }
        
        state = self.object_states[object_id]
        
        if event.event_type == "pickup":
            state['last_pickup'] = event.timestamp
            state['is_being_manipulated'] = True
        elif event.event_type == "drop":
            state['last_drop'] = event.timestamp
            state['is_being_manipulated'] = False
        elif event.event_type == "move":
            state['total_movements'] += 1
        elif event.event_type == "rotate":
            state['total_rotations'] += 1
    
    def get_manipulation_status(self, object_id: int) -> dict:
        """Nesne manipülasyon durumunu al"""
        if object_id not in self.object_states:
            return {"status": "unknown", "is_manipulated": False}
        
        state = self.object_states[object_id]
        
        return {
            "status": "manipulated" if state['is_being_manipulated'] else "stationary",
            "is_manipulated": state['is_being_manipulated'],
            "last_pickup": state['last_pickup'],
            "last_drop": state['last_drop'],
            "total_movements": state['total_movements'],
            "total_rotations": state['total_rotations']
        }


class RTSPRealtime3DTracker:
    """RTSP Real-time 3D tracking sistemi"""
    
    def __init__(self, rtsp_url: str, roi_bbox: Tuple[int, int, int, int] = None,
                 output_dir: str = "output/rtsp_3d_tracking", 
                 fps_limit: int = 15, save_analysis: bool = True):
        """
        Args:
            rtsp_url: RTSP kamera URL'i
            roi_bbox: ROI koordinatları [x1, y1, x2, y2]
            output_dir: Çıktı klasörü
            fps_limit: Maksimum FPS
            save_analysis: Analiz sonuçlarını kaydet
        """
        self.rtsp_url = rtsp_url
        self.roi_bbox = roi_bbox or [235, 1010, 780, 1241]
        self.output_dir = output_dir
        self.fps_limit = fps_limit
        self.save_analysis = save_analysis
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Core sistemler
        print("🚀 RTSP Real-time 3D Tracker başlatılıyor...")
        self.detector = Enhanced3DMetalDetector()
        self.motion_analyzer = MotionAnalyzer()
        
        # Tracking state
        self.is_running = False
        self.frame_count = 0
        self.last_poses: List[Object3DPose] = []
        self.current_fps = 0
        self.last_fps_time = time.time()
        
        # Threading
        self.frame_queue = queue.Queue(maxsize=5)
        self.result_queue = queue.Queue(maxsize=10)
        self.stop_event = threading.Event()
        
        # Analytics
        self.session_analytics = {
            'start_time': None,
            'total_frames': 0,
            'total_detections': 0,
            'total_motion_events': 0,
            'pickup_events': 0,
            'rotation_events': 0,
            'objects_tracked': set()
        }
        
        print("✅ RTSP sistem hazır!")
    
    def start_rtsp_tracking(self, display_results: bool = True, 
                           record_video: bool = False):
        """RTSP tracking başlat"""
        print(f"📡 RTSP bağlantısı kuruluyor: {self.rtsp_url}")
        
        # RTSP bağlantısı
        cap = cv2.VideoCapture(self.rtsp_url)
        
        if not cap.isOpened():
            print(f"❌ RTSP bağlantısı kurulamadı: {self.rtsp_url}")
            return
        
        # Kamera ayarları
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Buffer azalt
        
        print("📋 RTSP Real-time Kontroller:")
        print("   'q' - Çıkış")
        print("   'r' - ROI'yi yeniden ayarla")
        print("   's' - Anlık frame kaydet")
        print("   'c' - Tracking history'yi temizle")
        print("   'a' - Anlık analiz raporu")
        
        # Video kaydı
        video_writer = None
        if record_video:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            video_path = os.path.join(self.output_dir, f"rtsp_tracking_{timestamp}.mp4")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(video_path, fourcc, 15, (1280, 720))
            print(f"📹 Video kaydı: {video_path}")
        
        # Processing thread başlat
        processing_thread = threading.Thread(target=self._processing_worker)
        processing_thread.start()
        
        # Analytics başlat
        self.session_analytics['start_time'] = time.time()
        self.is_running = True
        
        try:
            last_frame_time = time.time()
            
            while self.is_running:
                ret, frame = cap.read()
                if not ret:
                    print("⚠️  Frame okunamadı, yeniden bağlanıyor...")
                    time.sleep(1)
                    continue
                
                # FPS kontrolü
                current_time = time.time()
                if current_time - last_frame_time < 1.0 / self.fps_limit:
                    continue
                last_frame_time = current_time
                
                self.frame_count += 1
                self.session_analytics['total_frames'] += 1
                
                # Frame'i processing queue'ya ekle
                if not self.frame_queue.full():
                    self.frame_queue.put((frame.copy(), self.frame_count, current_time))
                
                # Sonuçları al ve görselleştir
                processed_frame = self._get_processed_frame_with_analysis(frame)
                
                if display_results:
                    # Overlay bilgileri ekle
                    display_frame = self._add_comprehensive_overlay(processed_frame)
                    
                    cv2.imshow('RTSP Real-time 3D Metal Tracking', display_frame)
                    
                    # Video kaydı
                    if video_writer is not None:
                        video_writer.write(display_frame)
                    
                    # Klavye kontrolü
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('r'):
                        self.roi_bbox = self._select_new_roi(frame)
                        print(f"🎯 Yeni ROI: {self.roi_bbox}")
                    elif key == ord('s'):
                        self._save_current_frame(display_frame)
                    elif key == ord('c'):
                        self._clear_tracking_data()
                    elif key == ord('a'):
                        self._print_live_analysis()
                
                # FPS hesapla
                self._update_fps()
                
        except KeyboardInterrupt:
            print("\\n⏹️  Kullanıcı tarafından durduruldu!")
            
        finally:
            # Temizlik
            self.is_running = False
            self.stop_event.set()
            processing_thread.join()
            cap.release()
            
            if video_writer is not None:
                video_writer.release()
                print(f"✅ Video kaydedildi: {video_path}")
            
            cv2.destroyAllWindows()
            
            # Final analiz raporu
            self._save_session_report()
            
            print("✅ RTSP tracking tamamlandı!")
    
    def start_test_camera_tracking(self, camera_id: int = 0):
        """Test için USB kamera tracking"""
        print(f"📹 Test kamerası ile tracking: Camera {camera_id}")
        
        # USB kamera için RTSP URL simülasyonu
        self.rtsp_url = f"camera_{camera_id}"
        
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print(f"❌ Kamera {camera_id} açılamadı!")
            return
        
        # Kamera ayarları
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("📋 Test Kamera Kontrolleri:")
        print("   'q' - Çıkış")
        print("   'r' - ROI'yi yeniden ayarla") 
        print("   's' - Anlık frame kaydet")
        print("   'a' - Anlık analiz raporu")
        
        # Processing thread başlat
        processing_thread = threading.Thread(target=self._processing_worker)
        processing_thread.start()
        
        self.session_analytics['start_time'] = time.time()
        self.is_running = True
        
        try:
            while self.is_running:
                ret, frame = cap.read()
                if not ret:
                    print("⚠️  Frame okunamadı!")
                    break
                
                self.frame_count += 1
                self.session_analytics['total_frames'] += 1
                
                # Frame'i process et
                current_time = time.time()
                if not self.frame_queue.full():
                    self.frame_queue.put((frame.copy(), self.frame_count, current_time))
                
                # Sonuçları görselleştir
                processed_frame = self._get_processed_frame_with_analysis(frame)
                display_frame = self._add_comprehensive_overlay(processed_frame)
                
                cv2.imshow('Test Camera 3D Metal Tracking', display_frame)
                
                # Klavye kontrolü
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    self.roi_bbox = self._select_new_roi(frame)
                    print(f"🎯 Yeni ROI: {self.roi_bbox}")
                elif key == ord('s'):
                    self._save_current_frame(display_frame)
                elif key == ord('a'):
                    self._print_live_analysis()
                
                self._update_fps()
                
        except KeyboardInterrupt:
            print("\\n⏹️  Test durduruldu!")
            
        finally:
            self.is_running = False
            self.stop_event.set()
            processing_thread.join()
            cap.release()
            cv2.destroyAllWindows()
            
            self._save_session_report()
            print("✅ Test kamera tracking tamamlandı!")
    
    def _processing_worker(self):
        """Arka planda frame processing"""
        while not self.stop_event.is_set():
            try:
                if not self.frame_queue.empty():
                    frame, frame_id, timestamp = self.frame_queue.get(timeout=0.1)
                    
                    # 3D tracking ve motion analysis
                    object_poses, motion_events = self._process_frame_with_motion_analysis(frame)
                    
                    # Sonucu queue'ya koy
                    if not self.result_queue.full():
                        self.result_queue.put((object_poses, motion_events, frame_id, timestamp))
                    
                    # Analytics güncelle
                    if object_poses:
                        self.session_analytics['total_detections'] += len(object_poses)
                        for pose in object_poses:
                            self.session_analytics['objects_tracked'].add(pose.object_id)
                    
                    if motion_events:
                        self.session_analytics['total_motion_events'] += len(motion_events)
                        for event in motion_events:
                            if event.event_type == "pickup":
                                self.session_analytics['pickup_events'] += 1
                            elif event.event_type == "rotate":
                                self.session_analytics['rotation_events'] += 1
                        
            except queue.Empty:
                continue
            except Exception as e:
                print(f"⚠️  Processing hatası: {e}")
    
    def _process_frame_with_motion_analysis(self, frame: np.ndarray) -> Tuple[List[Object3DPose], List[MotionEvent]]:
        """Frame'i motion analysis ile işle"""
        try:
            # 3D tracking
            object_poses = self.detector.tracker_3d.process_detections(
                frame, 
                self._detect_objects_in_roi(frame), 
                self.roi_bbox
            )
            
            # Motion analysis
            motion_events = []
            if self.last_poses and object_poses:
                motion_events = self.motion_analyzer.analyze_motion(object_poses, self.last_poses)
            
            # Pose history güncelle
            self.last_poses = object_poses.copy()
            
            return object_poses, motion_events
            
        except Exception as e:
            print(f"⚠️  Frame processing hatası: {e}")
            return [], []
    
    def _detect_objects_in_roi(self, frame: np.ndarray):
        """ROI içerisinde nesne tespiti"""
        try:
            from PIL import Image
            import supervision as sv
            
            # PIL Image'e dönüştür
            pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            # Metal tespiti
            results = self.detector.model.predict(pil_frame, conf=0.1, verbose=False)
            
            if len(results) == 0:
                return sv.Detections.empty()
            
            detections = sv.Detections.from_ultralytics(results[0])
            
            # ROI filtresi
            roi_detections = self.detector.filter_detections_by_roi(detections, self.roi_bbox)
            
            return roi_detections
            
        except Exception as e:
            print(f"⚠️  Detection hatası: {e}")
            import supervision as sv
            return sv.Detections.empty()
    
    def _get_processed_frame_with_analysis(self, original_frame: np.ndarray) -> np.ndarray:
        """Motion analysis ile işlenmiş frame al"""
        processed_frame = original_frame.copy()
        
        # ROI çiz
        x1, y1, x2, y2 = self.roi_bbox
        cv2.rectangle(processed_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(processed_frame, f"ROI: {x2-x1}x{y2-y1}", 
                   (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Son tracking sonuçlarını al
        try:
            if not self.result_queue.empty():
                object_poses, motion_events, frame_id, timestamp = self.result_queue.get_nowait()
                
                # 3D tracking sonuçlarını çiz
                for pose in object_poses:
                    self._draw_3d_pose_on_frame(processed_frame, pose)
                
                # Motion events çiz
                for event in motion_events:
                    self._draw_motion_event_on_frame(processed_frame, event, object_poses)
                
        except queue.Empty:
            pass
        
        return processed_frame
    
    def _draw_3d_pose_on_frame(self, frame: np.ndarray, pose: Object3DPose):
        """3D pose'u frame üzerine çiz"""
        # Bbox çiz
        bbox_x1, bbox_y1, bbox_x2, bbox_y2 = pose.bbox
        
        # Manipulation durumuna göre renk
        manipulation_status = self.motion_analyzer.get_manipulation_status(pose.object_id)
        color = (0, 255, 255) if manipulation_status['is_manipulated'] else (0, 255, 0)
        
        cv2.rectangle(frame, (bbox_x1, bbox_y1), (bbox_x2, bbox_y2), color, 2)
        
        # Keypoint'leri çiz
        for kp in pose.keypoints:
            size = max(2, int(kp.confidence * 8))
            cv2.circle(frame, (int(kp.x), int(kp.y)), size, (0, 255, 255), -1)
            cv2.circle(frame, (int(kp.x), int(kp.y)), size+1, (255, 165, 0), 1)
        
        # 3D pose bilgileri
        pose_text = f"ID:{pose.object_id} | 3D:({pose.position[0]:.0f},{pose.position[1]:.0f},{pose.position[2]:.0f})"
        cv2.putText(frame, pose_text, 
                   (bbox_x1, bbox_y1-50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        rotation_text = f"Rot:({np.degrees(pose.rotation[0]):.1f},{np.degrees(pose.rotation[1]):.1f},{np.degrees(pose.rotation[2]):.1f})"
        cv2.putText(frame, rotation_text, 
                   (bbox_x1, bbox_y1-30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # Manipulation status
        status_text = f"Status: {manipulation_status['status'].upper()}"
        status_color = (0, 165, 255) if manipulation_status['is_manipulated'] else (0, 255, 0)
        cv2.putText(frame, status_text, 
                   (bbox_x1, bbox_y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 2)
    
    def _draw_motion_event_on_frame(self, frame: np.ndarray, event: MotionEvent, object_poses: List[Object3DPose]):
        """Motion event'i frame üzerine çiz"""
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
        
        # Event türüne göre görselleştirme
        if event.event_type == "pickup":
            # Yukarı ok
            cv2.arrowedLine(frame, (center_x, center_y), (center_x, center_y-50), (0, 255, 0), 3)
            cv2.putText(frame, "PICKUP!", (center_x-30, center_y-60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
        elif event.event_type == "drop":
            # Aşağı ok
            cv2.arrowedLine(frame, (center_x, center_y), (center_x, center_y+50), (0, 0, 255), 3)
            cv2.putText(frame, "DROP!", (center_x-25, center_y+70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
        elif event.event_type == "rotate":
            # Dönme işareti
            cv2.ellipse(frame, (center_x, center_y), (25, 25), 0, 0, 180, (255, 0, 255), 3)
            cv2.putText(frame, "ROTATE!", (center_x-35, center_y-35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
            
        elif event.event_type == "move":
            # Hareket vektörü
            motion_scale = 5
            end_x = int(center_x + event.motion_magnitude * motion_scale * np.cos(0))
            end_y = int(center_y + event.motion_magnitude * motion_scale * np.sin(0))
            cv2.arrowedLine(frame, (center_x, center_y), (end_x, end_y), (255, 255, 0), 2)
            cv2.putText(frame, "MOVE!", (center_x-25, center_y+35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    def _add_comprehensive_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Kapsamlı overlay bilgileri ekle"""
        # FPS bilgisi
        cv2.putText(frame, f"FPS: {self.current_fps:.1f}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Frame sayısı
        cv2.putText(frame, f"Frame: {self.frame_count}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Session analytics
        cv2.putText(frame, f"Tracked Objects: {len(self.session_analytics['objects_tracked'])}", 
                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.putText(frame, f"Motion Events: {self.session_analytics['total_motion_events']}", 
                   (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.putText(frame, f"Pickups: {self.session_analytics['pickup_events']}", 
                   (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Zaman bilgisi
        current_time = datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, current_time, 
                   (frame.shape[1]-150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # RTSP bilgisi
        cv2.putText(frame, f"RTSP: {self.rtsp_url[:30]}...", 
                   (frame.shape[1]-400, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame
    
    def _update_fps(self):
        """FPS güncelle"""
        current_time = time.time()
        if current_time - self.last_fps_time >= 1.0:
            self.current_fps = self.frame_count / (current_time - self.last_fps_time)
            self.last_fps_time = current_time
            self.frame_count = 0
    
    def _select_new_roi(self, frame: np.ndarray) -> Tuple[int, int, int, int]:
        """Yeni ROI seçimi"""
        print("🎯 Yeni ROI seçmek için mouse ile dikdörtgen çizin...")
        roi = cv2.selectROI("ROI Selection", frame, False)
        cv2.destroyWindow("ROI Selection")
        return (int(roi[0]), int(roi[1]), int(roi[0] + roi[2]), int(roi[1] + roi[3]))
    
    def _save_current_frame(self, frame: np.ndarray):
        """Mevcut frame'i kaydet"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"rtsp_frame_{self.frame_count}_{timestamp}.jpg"
        filepath = os.path.join(self.output_dir, filename)
        cv2.imwrite(filepath, frame)
        print(f"📷 Frame kaydedildi: {filename}")
    
    def _clear_tracking_data(self):
        """Tracking verilerini temizle"""
        self.last_poses.clear()
        self.motion_analyzer.motion_events.clear()
        self.motion_analyzer.object_states.clear()
        print("🗑️  Tracking verileri temizlendi!")
    
    def _print_live_analysis(self):
        """Canlı analiz raporu yazdır"""
        print("\\n" + "="*60)
        print("📊 ANLIK ANALİZ RAPORU")
        print("="*60)
        
        # Session bilgileri
        session_time = time.time() - self.session_analytics['start_time']
        print(f"⏱️  Session süresi: {session_time:.1f} saniye")
        print(f"📹 Toplam frame: {self.session_analytics['total_frames']}")
        print(f"🎯 Ortalama FPS: {self.session_analytics['total_frames']/session_time:.1f}")
        
        # Detection bilgileri
        print(f"\\n🔍 TESPİT İSTATİSTİKLERİ:")
        print(f"   ├─ Toplam tespit: {self.session_analytics['total_detections']}")
        print(f"   ├─ Takip edilen nesne: {len(self.session_analytics['objects_tracked'])}")
        print(f"   └─ Nesne ID'leri: {sorted(list(self.session_analytics['objects_tracked']))}")
        
        # Motion analizi
        print(f"\\n🚀 HAREKET ANALİZİ:")
        print(f"   ├─ Toplam hareket olayı: {self.session_analytics['total_motion_events']}")
        print(f"   ├─ Pickup olayları: {self.session_analytics['pickup_events']}")
        print(f"   └─ Dönme olayları: {self.session_analytics['rotation_events']}")
        
        # Nesne durumları
        if self.motion_analyzer.object_states:
            print(f"\\n🎪 NESNE DURUMLARI:")
            for obj_id, state in self.motion_analyzer.object_states.items():
                status = "MANIPULE EDİLİYOR" if state['is_being_manipulated'] else "SABİT"
                print(f"   ├─ Nesne {obj_id}: {status}")
                print(f"   │   ├─ Toplam hareket: {state['total_movements']}")
                print(f"   │   └─ Toplam dönme: {state['total_rotations']}")
        
        print("="*60)
    
    def _save_session_report(self):
        """Session raporu kaydet"""
        if not self.save_analysis:
            return
            
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = os.path.join(self.output_dir, f"rtsp_session_report_{timestamp}.json")
        
        # Session süresi hesapla
        session_duration = time.time() - self.session_analytics['start_time']
        
        final_report = {
            "session_info": {
                "rtsp_url": self.rtsp_url,
                "start_time": datetime.fromtimestamp(self.session_analytics['start_time']).isoformat(),
                "end_time": datetime.now().isoformat(),
                "duration_seconds": session_duration,
                "roi_bbox": self.roi_bbox,
                "total_frames": self.session_analytics['total_frames'],
                "average_fps": self.session_analytics['total_frames'] / session_duration if session_duration > 0 else 0
            },
            "detection_summary": {
                "total_detections": self.session_analytics['total_detections'],
                "unique_objects_tracked": len(self.session_analytics['objects_tracked']),
                "object_ids": sorted(list(self.session_analytics['objects_tracked']))
            },
            "motion_analysis": {
                "total_motion_events": self.session_analytics['total_motion_events'],
                "pickup_events": self.session_analytics['pickup_events'],
                "rotation_events": self.session_analytics['rotation_events'],
                "motion_events_detail": [event.to_dict() for event in self.motion_analyzer.motion_events]
            },
            "object_states": {
                str(obj_id): {
                    "is_being_manipulated": state['is_being_manipulated'],
                    "total_movements": state['total_movements'],
                    "total_rotations": state['total_rotations'],
                    "last_pickup": state['last_pickup'],
                    "last_drop": state['last_drop']
                }
                for obj_id, state in self.motion_analyzer.object_states.items()
            }
        }
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(final_report, f, indent=2, ensure_ascii=False)
        
        print(f"📊 Session raporu kaydedildi: {report_path}")


def main():
    """Ana fonksiyon"""
    print("📡 RTSP Real-time 3D Metal Detection & Motion Analysis")
    print("=" * 70)
    
    print("Seçenekler:")
    print("1. RTSP kamera ile real-time tracking")
    print("2. Test kamerası ile tracking (USB Camera)")
    print("3. Demo - Önceden kaydedilmiş RTSP URL'i ile test")
    
    choice = input("\\nSeçiminizi yapın (1-3): ").strip()
    
    if choice == "1":
        # RTSP kamera
        rtsp_url = input("RTSP URL'ini girin (örn: rtsp://192.168.1.100:554/stream): ").strip()
        if not rtsp_url:
            print("❌ Geçerli RTSP URL'i girmelisiniz!")
            return
        
        # ROI seçimi
        roi_choice = input("Özel ROI seçmek istiyor musunuz? (y/N): ").strip().lower()
        roi_bbox = None
        
        if roi_choice == 'y':
            print("ROI koordinatlarını girin (format: x1,y1,x2,y2):")
            roi_input = input("ROI (örn: 235,1010,780,1241): ").strip()
            try:
                roi_coords = [int(x.strip()) for x in roi_input.split(',')]
                if len(roi_coords) == 4:
                    roi_bbox = tuple(roi_coords)
                    print(f"✅ ROI ayarlandı: {roi_bbox}")
                else:
                    print("⚠️  Geçersiz ROI formatı, varsayılan kullanılacak")
            except ValueError:
                print("⚠️  ROI parsing hatası, varsayılan kullanılacak")
        
        # Video kayıt seçimi
        record_choice = input("Video kaydı yapmak istiyor musunuz? (y/N): ").strip().lower()
        record_video = record_choice == 'y'
        
        # Tracker başlat
        tracker = RTSPRealtime3DTracker(
            rtsp_url=rtsp_url,
            roi_bbox=roi_bbox
        )
        
        tracker.start_rtsp_tracking(
            display_results=True,
            record_video=record_video
        )
        
    elif choice == "2":
        # Test kamerası
        camera_id = input("Kamera ID (varsayılan 0): ").strip()
        camera_id = int(camera_id) if camera_id else 0
        
        tracker = RTSPRealtime3DTracker(
            rtsp_url=f"test_camera_{camera_id}",
            roi_bbox=[235, 1010, 780, 1241]
        )
        
        tracker.start_test_camera_tracking(camera_id=camera_id)
        
    elif choice == "3":
        # Demo RTSP URL'leri
        demo_urls = [
            "rtsp://demo.url/stream1",
            "rtsp://192.168.1.100:554/live",
            "rtsp://admin:HeysemAI246@192.168.150.59"
        ]
        
        print("Demo RTSP URL'leri:")
        for i, url in enumerate(demo_urls, 1):
            print(f"{i}. {url}")
        
        url_choice = input("URL seçin (1-3) veya kendi URL'inizi girin: ").strip()
        
        if url_choice in ['1', '2', '3']:
            selected_url = demo_urls[int(url_choice) - 1]
        else:
            selected_url = url_choice
        
        print(f"🎬 Demo URL: {selected_url}")
        print("⚠️  Gerçek bağlantı olmadığı için test kamerası simüle edilecek...")
        
        # Demo için test kamerası kullan
        tracker = RTSPRealtime3DTracker(
            rtsp_url=selected_url,
            roi_bbox=[235, 1010, 780, 1241]
        )
        
        tracker.start_test_camera_tracking(camera_id=0)
    
    else:
        print("❌ Geçersiz seçim!")


if __name__ == "__main__":
    main()

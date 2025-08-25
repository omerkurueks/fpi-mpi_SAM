"""
RTSP Metal Detection Test - Kamera Simülasyonu
IP kamera erişimi yokken sistem testleri için simulasyon
"""

import cv2
import numpy as np
import time
from datetime import datetime
import json
import os
import sys
from typing import List, Tuple

# Add src directory to path
sys.path.append('src')

from keypoint_3d_tracker import KeyPoint3DTracker, Object3DPose, KeyPoint3D
from main_3d_enhanced import Enhanced3DMetalDetector


class MetalDetectionRTSPSimulator:
    """RTSP Metal Detection Simulator"""
    
    def __init__(self):
        """Simulatör başlatıcı"""
        self.output_dir = "output/rtsp_simulation"
        os.makedirs(self.output_dir, exist_ok=True)
        
        print("🎭 RTSP Metal Detection Simulator")
        print("=" * 50)
        print("🚀 3D Metal Detection sistem başlatılıyor...")
        
        # Core detector
        self.detector = Enhanced3DMetalDetector()
        
        # Test parametreleri
        self.roi_bbox = [235, 510, 780, 821]  # Adjusted for 1280x720
        self.frame_count = 0
        self.session_stats = {
            'start_time': time.time(),
            'total_frames': 0,
            'total_detections': 0,
            'motion_events': 0
        }
        
        print("✅ Simulator hazır!")
    
    def run_simulation(self):
        """Simulasyon çalıştır"""
        print("\n📹 Test Kamerası ile Metal Detection Simulasyonu")
        print("=" * 60)
        
        # Test kamerası (webcam)
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Test kamerası açılamadı!")
            print("🔄 Test görüntüsü ile demo çalışıyor...")
            self._run_image_demo()
            return
        
        # Kamera ayarları
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print("✅ Test kamerası aktif!")
        print("\n📋 Kontroller:")
        print("   'q' - Çıkış")
        print("   's' - Frame kaydet")
        print("   'd' - Detection analizi")
        print("   'r' - ROI ayarla")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("⚠️ Kamera frame'i okunamadı!")
                    break
                
                self.frame_count += 1
                self.session_stats['total_frames'] += 1
                
                # Metal detection ve 3D tracking
                processed_frame = self._process_frame_simulation(frame)
                
                # Display
                cv2.imshow('RTSP Metal Detection Simulator', processed_frame)
                
                # Keyboard controls
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self._save_simulation_frame(processed_frame)
                elif key == ord('d'):
                    self._print_detection_analysis()
                elif key == ord('r'):
                    self._adjust_roi(frame)
                
        except KeyboardInterrupt:
            print("\n⏹️ Simulasyon durduruldu!")
            
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self._save_simulation_report()
            print("✅ Simulation tamamlandı!")
    
    def _run_image_demo(self):
        """Test görüntüsü ile demo"""
        print("🖼️ Test görüntüsü yükleniyor...")
        
        # Test görüntüsü
        test_image_path = "data/fpi.jpeg"
        if not os.path.exists(test_image_path):
            print(f"❌ Test görüntüsü bulunamadı: {test_image_path}")
            return
        
        frame = cv2.imread(test_image_path)
        if frame is None:
            print("❌ Test görüntüsü yüklenemedi!")
            return
        
        print("✅ Test görüntüsü yüklendi!")
        print("\n📋 Demo Kontroller:")
        print("   'q' - Çıkış")
        print("   's' - Sonuç kaydet")
        print("   'd' - Detection detayları")
        
        # Process frame
        processed_frame = self._process_frame_simulation(frame)
        
        while True:
            cv2.imshow('RTSP Metal Detection Demo - Test Image', processed_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                self._save_simulation_frame(processed_frame)
            elif key == ord('d'):
                self._print_detection_analysis()
        
        cv2.destroyAllWindows()
    
    def _process_frame_simulation(self, frame: np.ndarray) -> np.ndarray:
        """Frame'i simülasyon için işle"""
        processed_frame = frame.copy()
        
        try:
            # Object detection with RTSP simulation
            detections = self._simulate_metal_detection(frame)
            
            if detections is not None and len(detections) > 0:
                # 3D tracking
                object_poses = self.detector.tracker_3d.process_detections(
                    frame, detections, self.roi_bbox
                )
                
                if object_poses:
                    self.session_stats['total_detections'] += len(object_poses)
                    
                    # Visualization
                    self._draw_simulation_results(processed_frame, object_poses)
            
            # ROI ve overlay
            self._draw_roi_and_overlay(processed_frame)
            
        except Exception as e:
            print(f"⚠️ Simulation processing error: {e}")
            self._draw_roi_and_overlay(processed_frame)
        
        return processed_frame
    
    def _simulate_metal_detection(self, frame):
        """Metal detection simülasyonu"""
        try:
            from PIL import Image
            import supervision as sv
            
            # PIL formatına çevir
            pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            # YOLOE metal detection
            results = self.detector.model.predict(pil_frame, conf=0.1, verbose=False)
            
            if len(results) == 0:
                return sv.Detections.empty()
            
            detections = sv.Detections.from_ultralytics(results[0])
            
            # ROI filtresi
            roi_detections = self.detector.filter_detections_by_roi(detections, self.roi_bbox)
            
            return roi_detections
            
        except Exception as e:
            print(f"⚠️ Detection simulation error: {e}")
            import supervision as sv
            return sv.Detections.empty()
    
    def _draw_simulation_results(self, frame, object_poses):
        """Simulation sonuçları çiz"""
        for i, pose in enumerate(object_poses):
            bbox_x1, bbox_y1, bbox_x2, bbox_y2 = pose.bbox
            
            # Detection bbox
            cv2.rectangle(frame, (bbox_x1, bbox_y1), (bbox_x2, bbox_y2), (0, 255, 0), 3)
            
            # Keypoints
            for kp in pose.keypoints:
                size = max(3, int(kp.confidence * 8))
                cv2.circle(frame, (int(kp.x), int(kp.y)), size, (0, 255, 255), -1)
                cv2.circle(frame, (int(kp.x), int(kp.y)), size+1, (255, 165, 0), 2)
            
            # 3D pose bilgileri
            pos_text = f"3D Pos: ({pose.position[0]:.1f}, {pose.position[1]:.1f}, {pose.position[2]:.1f})"
            cv2.putText(frame, pos_text, (bbox_x1, bbox_y1-30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Keypoint sayısı
            kp_text = f"Keypoints: {len(pose.keypoints)} (Conf: {np.mean([kp.confidence for kp in pose.keypoints]):.2f})"
            cv2.putText(frame, kp_text, (bbox_x1, bbox_y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Rotation info
            rot_text = f"Rotation: R({np.degrees(pose.rotation[0]):.1f}°) P({np.degrees(pose.rotation[1]):.1f}°) Y({np.degrees(pose.rotation[2]):.1f}°)"
            cv2.putText(frame, rot_text, (bbox_x1, bbox_y2+20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 165, 0), 1)
    
    def _draw_roi_and_overlay(self, frame):
        """ROI ve overlay bilgileri"""
        # ROI
        x1, y1, x2, y2 = self.roi_bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(frame, f"ROI: {x2-x1}x{y2-y1}", 
                   (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Overlay info
        cv2.putText(frame, f"Frame: {self.frame_count}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.putText(frame, f"Total Detections: {self.session_stats['total_detections']}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # RTSP simulation mode
        cv2.putText(frame, "RTSP SIMULATION MODE", 
                   (10, frame.shape[0]-30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        
        # Timestamp
        timestamp = datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, timestamp, 
                   (frame.shape[1]-100, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    def _adjust_roi(self, frame):
        """ROI ayarlama"""
        print("🎯 Yeni ROI seçin...")
        roi = cv2.selectROI("ROI Selection", frame, False)
        cv2.destroyWindow("ROI Selection")
        
        if roi[2] > 0 and roi[3] > 0:
            self.roi_bbox = [int(roi[0]), int(roi[1]), 
                           int(roi[0] + roi[2]), int(roi[1] + roi[3])]
            print(f"✅ Yeni ROI: {self.roi_bbox}")
    
    def _save_simulation_frame(self, frame):
        """Simulation frame kaydet"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"simulation_frame_{self.frame_count}_{timestamp}.jpg"
        filepath = os.path.join(self.output_dir, filename)
        cv2.imwrite(filepath, frame)
        print(f"📷 Simulation frame kaydedildi: {filename}")
    
    def _print_detection_analysis(self):
        """Detection analizi yazdır"""
        session_time = time.time() - self.session_stats['start_time']
        
        print("\n" + "="*50)
        print("🔍 RTSP SIMULATION DETECTION ANALİZİ")
        print("="*50)
        print(f"⏱️ Simulation süresi: {session_time:.1f} saniye")
        print(f"📹 Toplam frame: {self.session_stats['total_frames']}")
        print(f"🎯 FPS: {self.session_stats['total_frames']/session_time:.1f}")
        print(f"🔍 Toplam tespit: {self.session_stats['total_detections']}")
        print(f"🎯 ROI: {self.roi_bbox}")
        print("="*50)
    
    def _save_simulation_report(self):
        """Simulation raporu kaydet"""
        session_time = time.time() - self.session_stats['start_time']
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        report = {
            "simulation_info": {
                "mode": "RTSP Simulation",
                "start_time": datetime.fromtimestamp(self.session_stats['start_time']).isoformat(),
                "end_time": datetime.now().isoformat(),
                "duration_seconds": session_time,
                "roi_bbox": self.roi_bbox
            },
            "statistics": {
                "total_frames": self.session_stats['total_frames'],
                "average_fps": self.session_stats['total_frames'] / session_time if session_time > 0 else 0,
                "total_detections": self.session_stats['total_detections'],
                "detection_rate": self.session_stats['total_detections'] / self.session_stats['total_frames'] if self.session_stats['total_frames'] > 0 else 0
            }
        }
        
        report_path = os.path.join(self.output_dir, f"simulation_report_{timestamp}.json")
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"📊 Simulation raporu kaydedildi: {report_path}")


def main():
    """Ana fonksiyon"""
    print("🎭 RTSP Metal Detection Simulator")
    print("IP kamera erişimi olmadığı durumlarda sistem testi")
    print("=" * 60)
    
    simulator = MetalDetectionRTSPSimulator()
    simulator.run_simulation()


if __name__ == "__main__":
    main()

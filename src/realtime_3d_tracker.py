"""
Simple Real-time 3D Tracker - NO MENUS!
Karmaşık menü sistemleri kaldırıldı, direkt RTSP ile çalışır!
"""

import cv2
import numpy as np
import time
from datetime import datetime
import sys
import os

class SimpleRealTime3DTracker:
    """Basit Real-time 3D Tracker - Menüsüz!"""
    
    def __init__(self, rtsp_url="rtsp://admin:HeysemAI246@192.168.150.59"):
        """Direkt RTSP URL ile başlatıcı"""
        self.rtsp_url = rtsp_url
        self.detector = None
        self.frame_count = 0
        self.detection_count = 0
        
        print("🚀 Simple Real-time 3D Tracker başlatılıyor...")
        print(f"🔗 RTSP: {rtsp_url}")
        print("📋 Basit kontroller: 'q'=Çıkış, 's'=Kaydet")
        
        # Enhanced detector import
        try:
            from main_3d_enhanced import Enhanced3DMetalDetector
            self.detector = Enhanced3DMetalDetector()
            print("✅ 3D Detector hazır!")
        except Exception as e:
            print(f"❌ Detector hatası: {e}")
    
    def start_simple_tracking(self):
        """Basit tracking başlat - menü yok!"""
        print("\n📡 RTSP bağlantısı kuruluyor...")
        
        cap = cv2.VideoCapture(self.rtsp_url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        if not cap.isOpened():
            print("❌ RTSP bağlantısı başarısız!")
            return
        
        print("✅ RTSP bağlantısı başarılı!")
        print("🎯 Tracking başladı...\n")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("⚠️ Frame alınamadı...")
                    continue
                
                self.frame_count += 1
                
                # Her 3 frame'de detection
                if self.frame_count % 3 == 0:
                    detections = self._simple_detect(frame)
                    frame = self._simple_draw(frame, detections)
                
                # Basit overlay
                self._simple_overlay(frame)
                
                # Display
                cv2.imshow('Simple 3D Tracker', frame)
                
                # Controls
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self._simple_save(frame)
                
        except KeyboardInterrupt:
            print("\n⏹️ Durduruldu!")
            
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self._simple_report()
    
    def _simple_detect(self, frame):
        """Basit detection"""
        if not self.detector:
            return []
        
        try:
            from PIL import Image
            import supervision as sv
            
            pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            results = self.detector.model.predict(pil_frame, conf=0.1, verbose=False)
            
            if not results:
                return []
            
            detections = sv.Detections.from_ultralytics(results[0])
            
            detection_list = []
            for i in range(len(detections.xyxy)):
                x1, y1, x2, y2 = detections.xyxy[i].astype(int)
                conf = float(detections.confidence[i])
                
                detection_list.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': conf
                })
            
            self.detection_count += len(detection_list)
            return detection_list
            
        except:
            return []
    
    def _simple_draw(self, frame, detections):
        """Basit çizim"""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            
            color = (0, 255, 0) if conf > 0.3 else (0, 255, 255)
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{conf:.2f}", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        return frame
    
    def _simple_overlay(self, frame):
        """Basit overlay"""
        cv2.putText(frame, f"Frame: {self.frame_count}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Detections: {self.detection_count}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    def _simple_save(self, frame):
        """Basit kaydetme"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"output/simple_3d_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        print(f"📷 Kaydedildi: {filename}")
    
    def _simple_report(self):
        """Basit rapor"""
        print(f"\n✅ Basit tracking tamamlandı!")
        print(f"📹 Frame: {self.frame_count}")
        print(f"🔍 Detection: {self.detection_count}")


# ESKI KARMAŞIK SİSTEM - KULLANILMIYOR ARTIK
class RealTime3DTracker:
    """Real-time 3D tracking sistemi"""
    
    def __init__(self, roi_bbox: Tuple[int, int, int, int] = None, 
                 output_dir: str = "output/realtime_3d", 
                 save_frames: bool = True):
        """
        Args:
            roi_bbox: ROI koordinatları [x1, y1, x2, y2]
            output_dir: Çıktı klasörü
            save_frames: Frame'leri kaydet
        """
        self.roi_bbox = roi_bbox or [235, 1010, 780, 1241]
        self.output_dir = output_dir
        self.save_frames = save_frames
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Enhanced detector başlat
        print("🚀 Real-time 3D Tracker başlatılıyor...")
        self.detector = Enhanced3DMetalDetector()
        
        # Tracking parametreleri
        self.frame_count = 0
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
        # Threading için
        self.frame_queue = queue.Queue(maxsize=10)
        self.result_queue = queue.Queue(maxsize=10)
        self.stop_processing = threading.Event()
        
        # Tracking history
        self.tracking_history = []
        
        print("✅ Real-time sistem hazır!")
    
    def start_camera_tracking(self, camera_id: int = 0, display_results: bool = True):
        """Kamera ile real-time tracking"""
        print(f"📹 Kamera {camera_id} ile real-time tracking başlatılıyor...")
        
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print(f"❌ Kamera {camera_id} açılamadı!")
            return
        
        # Kamera ayarları
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("📋 Kontroller:")
        print("   'q' - Çıkış")
        print("   'r' - ROI'yi yeniden ayarla")
        print("   's' - Anlık frame kaydet")
        print("   'c' - Tracking history'yi temizle")
        
        # Processing thread başlat
        processing_thread = threading.Thread(target=self._processing_worker)
        processing_thread.start()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("⚠️  Frame okunamadı!")
                    break
                
                self.frame_count += 1
                
                # Frame'i processing queue'ya ekle
                if not self.frame_queue.full():
                    self.frame_queue.put((frame.copy(), self.frame_count))
                
                # Sonuçları al
                processed_frame = self._get_processed_frame(frame)
                
                if display_results:
                    # FPS hesapla ve göster
                    processed_frame = self._add_overlay_info(processed_frame)
                    
                    cv2.imshow('Real-time 3D Metal Tracking', processed_frame)
                    
                    # Klavye kontrolü
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('r'):
                        self.roi_bbox = self._select_new_roi(frame)
                        print(f"🎯 Yeni ROI: {self.roi_bbox}")
                    elif key == ord('s'):
                        self._save_current_frame(processed_frame)
                    elif key == ord('c'):
                        self._clear_tracking_history()
                
                # FPS hesaplama
                self._update_fps()
                
        except KeyboardInterrupt:
            print("\n⏹️  Kullanıcı tarafından durduruldu!")
            
        finally:
            # Temizlik
            self.stop_processing.set()
            processing_thread.join()
            cap.release()
            cv2.destroyAllWindows()
            
            # Son raporu kaydet
            self._save_final_report()
            
            print("✅ Real-time tracking tamamlandı!")
    
    def start_video_tracking(self, video_path: str, output_video: bool = True):
        """Video dosyası ile tracking"""
        print(f"🎬 Video tracking başlatılıyor: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"❌ Video dosyası açılamadı: {video_path}")
            return
        
        # Video bilgileri
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"📊 Video bilgileri: {total_frames} frame, {fps:.1f} FPS, {width}x{height}")
        
        # Output video writer
        output_writer = None
        if output_video:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_video_path = os.path.join(self.output_dir, f"tracked_video_{timestamp}.mp4")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            output_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
            print(f"📹 Çıktı video: {output_video_path}")
        
        # Processing thread başlat
        processing_thread = threading.Thread(target=self._processing_worker)
        processing_thread.start()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                self.frame_count += 1
                
                # Progress göster
                progress = (self.frame_count / total_frames) * 100
                print(f"\\r⏳ İşleniyor: {progress:.1f}% ({self.frame_count}/{total_frames})", end="", flush=True)
                
                # Frame'i process et
                if not self.frame_queue.full():
                    self.frame_queue.put((frame.copy(), self.frame_count))
                
                processed_frame = self._get_processed_frame(frame)
                
                # Video'ya kaydet
                if output_writer is not None:
                    processed_frame_with_info = self._add_overlay_info(processed_frame)
                    output_writer.write(processed_frame_with_info)
                
                # FPS güncelle
                self._update_fps()
                
        except KeyboardInterrupt:
            print("\\n⏹️  İşlem durduruldu!")
            
        finally:
            # Temizlik
            self.stop_processing.set()
            processing_thread.join()
            cap.release()
            
            if output_writer is not None:
                output_writer.release()
                print(f"\\n✅ Video kaydedildi: {output_video_path}")
            
            # Son rapor
            self._save_final_report()
            
            print("\\n✅ Video tracking tamamlandı!")
    
    def _processing_worker(self):
        """Arka planda frame processing"""
        while not self.stop_processing.is_set():
            try:
                if not self.frame_queue.empty():
                    frame, frame_id = self.frame_queue.get(timeout=0.1)
                    
                    # 3D tracking yap
                    object_poses = self._process_frame_for_3d(frame)
                    
                    # Sonucu queue'ya koy
                    if not self.result_queue.full():
                        self.result_queue.put((object_poses, frame_id))
                    
                    # History'ye ekle
                    if object_poses:
                        self.tracking_history.append({
                            'frame_id': frame_id,
                            'timestamp': time.time(),
                            'object_count': len(object_poses),
                            'poses': [pose.to_dict() for pose in object_poses]
                        })
                        
            except queue.Empty:
                continue
            except Exception as e:
                print(f"⚠️  Processing hatası: {e}")
    
    def _process_frame_for_3d(self, frame: np.ndarray) -> List[Object3DPose]:
        """Frame'i 3D tracking için işle"""
        try:
            # PIL Image'e dönüştür
            from PIL import Image
            pil_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            # Metal tespiti
            results = self.detector.model.predict(pil_frame, conf=0.1, verbose=False)
            
            if len(results) == 0:
                return []
            
            import supervision as sv
            detections = sv.Detections.from_ultralytics(results[0])
            
            # ROI filtresi
            roi_detections = self.detector.filter_detections_by_roi(detections, self.roi_bbox)
            
            if len(roi_detections) == 0:
                return []
            
            # 3D tracking
            object_poses = self.detector.tracker_3d.process_detections(frame, roi_detections, self.roi_bbox)
            
            return object_poses
            
        except Exception as e:
            print(f"⚠️  Frame processing hatası: {e}")
            return []
    
    def _get_processed_frame(self, original_frame: np.ndarray) -> np.ndarray:
        """İşlenmiş frame al"""
        processed_frame = original_frame.copy()
        
        # ROI çiz
        x1, y1, x2, y2 = self.roi_bbox
        cv2.rectangle(processed_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(processed_frame, f"ROI: {x2-x1}x{y2-y1}", 
                   (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Son 3D tracking sonuçlarını al
        try:
            if not self.result_queue.empty():
                object_poses, frame_id = self.result_queue.get_nowait()
                
                # 3D tracking sonuçlarını çiz
                for pose in object_poses:
                    # Bbox çiz
                    bbox_x1, bbox_y1, bbox_x2, bbox_y2 = pose.bbox
                    cv2.rectangle(processed_frame, (bbox_x1, bbox_y1), (bbox_x2, bbox_y2), (0, 255, 0), 2)
                    
                    # Keypoint'leri çiz
                    for kp in pose.keypoints:
                        size = max(2, int(kp.confidence * 8))
                        cv2.circle(processed_frame, (int(kp.x), int(kp.y)), size, (0, 255, 255), -1)
                        cv2.circle(processed_frame, (int(kp.x), int(kp.y)), size+1, (255, 165, 0), 1)
                    
                    # 3D pose bilgileri
                    pose_text = f"ID:{pose.object_id} | 3D:({pose.position[0]:.0f},{pose.position[1]:.0f},{pose.position[2]:.0f})"
                    cv2.putText(processed_frame, pose_text, 
                               (bbox_x1, bbox_y1-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                    
                    rotation_text = f"Rot:({np.degrees(pose.rotation[0]):.1f},{np.degrees(pose.rotation[1]):.1f},{np.degrees(pose.rotation[2]):.1f})"
                    cv2.putText(processed_frame, rotation_text, 
                               (bbox_x1, bbox_y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                    
                    # Motion vector çiz
                    motion_vector = self.detector.tracker_3d.motion_tracker.calculate_motion_vector(pose.object_id)
                    if motion_vector is not None:
                        center_x = (bbox_x1 + bbox_x2) // 2
                        center_y = (bbox_y1 + bbox_y2) // 2
                        
                        # Motion vektörünü çiz (ölçeklenmiş)
                        scale = 2
                        end_x = int(center_x + motion_vector[0] * scale)
                        end_y = int(center_y + motion_vector[1] * scale)
                        
                        cv2.arrowedLine(processed_frame, (center_x, center_y), (end_x, end_y), (255, 0, 255), 2)
                        
        except queue.Empty:
            pass
        
        return processed_frame
    
    def _add_overlay_info(self, frame: np.ndarray) -> np.ndarray:
        """Overlay bilgileri ekle"""
        # FPS bilgisi
        cv2.putText(frame, f"FPS: {self.current_fps:.1f}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Frame sayısı
        cv2.putText(frame, f"Frame: {self.frame_count}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Tracking history sayısı
        cv2.putText(frame, f"Tracked Objects: {len(self.tracking_history)}", 
                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Zaman bilgisi
        current_time = datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, current_time, 
                   (frame.shape[1]-150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return frame
    
    def _update_fps(self):
        """FPS güncelle"""
        self.fps_counter += 1
        if self.fps_counter % 30 == 0:  # Her 30 frame'de bir güncelle
            current_time = time.time()
            elapsed = current_time - self.fps_start_time
            if elapsed > 0:
                self.current_fps = 30 / elapsed
            self.fps_start_time = current_time
    
    def _select_new_roi(self, frame: np.ndarray) -> Tuple[int, int, int, int]:
        """Yeni ROI seçimi"""
        print("🎯 Yeni ROI seçmek için mouse ile dikdörtgen çizin...")
        roi = cv2.selectROI("ROI Selection", frame, False)
        cv2.destroyWindow("ROI Selection")
        return (int(roi[0]), int(roi[1]), int(roi[0] + roi[2]), int(roi[1] + roi[3]))
    
    def _save_current_frame(self, frame: np.ndarray):
        """Mevcut frame'i kaydet"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"frame_{self.frame_count}_{timestamp}.jpg"
        filepath = os.path.join(self.output_dir, filename)
        cv2.imwrite(filepath, frame)
        print(f"📷 Frame kaydedildi: {filename}")
    
    def _clear_tracking_history(self):
        """Tracking history'yi temizle"""
        self.tracking_history.clear()
        print("🗑️  Tracking history temizlendi!")
    
    def _save_final_report(self):
        """Son raporu kaydet"""
        if not self.tracking_history:
            return
            
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = os.path.join(self.output_dir, f"realtime_tracking_report_{timestamp}.json")
        
        final_report = {
            "session_info": {
                "start_time": datetime.now().isoformat(),
                "total_frames": self.frame_count,
                "roi_bbox": self.roi_bbox,
                "total_tracked_objects": len(self.tracking_history)
            },
            "tracking_history": self.tracking_history,
            "summary_statistics": self._calculate_summary_stats()
        }
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(final_report, f, indent=2, ensure_ascii=False)
        
        print(f"📊 Final rapor kaydedildi: {report_path}")
    
    def _calculate_summary_stats(self) -> dict:
        """Özet istatistikler"""
        if not self.tracking_history:
            return {}
        
        object_counts = [entry['object_count'] for entry in self.tracking_history]
        
        return {
            "avg_objects_per_frame": float(np.mean(object_counts)),
            "max_objects_detected": int(np.max(object_counts)),
            "min_objects_detected": int(np.min(object_counts)),
            "frames_with_detection": len([c for c in object_counts if c > 0]),
            "detection_rate": len([c for c in object_counts if c > 0]) / len(object_counts)
        }


def main():
    """Ana fonksiyon"""
    print("🎬 Real-time 3D Metal Tracking Sistemi")
    print("=" * 50)
    
    # ROI koordinatları (varsayılan)
    roi_bbox = [235, 1010, 780, 1241]
    
    print("Seçenekler:")
    print("1. Kamera ile real-time tracking")
    print("2. Video dosyası ile tracking") 
    print("3. Özel ROI ile kamera tracking")
    
    choice = input("\\nSeçiminizi yapın (1-3): ").strip()
    
    tracker = RealTime3DTracker(roi_bbox=roi_bbox)
    
    if choice == "1":
        # Kamera tracking
        camera_id = input("Kamera ID (varsayılan 0): ").strip()
        camera_id = int(camera_id) if camera_id else 0
        tracker.start_camera_tracking(camera_id=camera_id)
        
    elif choice == "2":
        # Video tracking
        video_path = input("Video dosyası yolu: ").strip()
        if os.path.exists(video_path):
            tracker.start_video_tracking(video_path)
        else:
            print("❌ Video dosyası bulunamadı!")
            
    elif choice == "3":
        # Özel ROI ile kamera
        print("İlk olarak ROI seçimi yapılacak...")
        camera_id = input("Kamera ID (varsayılan 0): ").strip()
        camera_id = int(camera_id) if camera_id else 0
        
        # Geçici kamera açıp ROI seçtir
        cap = cv2.VideoCapture(camera_id)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                roi = cv2.selectROI("ROI Selection", frame, False)
                custom_roi = (int(roi[0]), int(roi[1]), int(roi[0] + roi[2]), int(roi[1] + roi[3]))
                tracker.roi_bbox = custom_roi
                print(f"🎯 Özel ROI seçildi: {custom_roi}")
                cv2.destroyAllWindows()
                cap.release()
                
                # Tracking başlat
                tracker.start_camera_tracking(camera_id=camera_id)
            else:
                print("❌ Kamera frame'i alınamadı!")
        else:
            print("❌ Kamera açılamadı!")
    
    else:
        print("❌ Geçersiz seçim!")


if __name__ == "__main__":
    main()

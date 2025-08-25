"""
Basit RTSP Motion Tracking Demo
Test kamerası ile real-time motion tracking demonstrasyonu
"""

import cv2
import numpy as np
import time
from datetime import datetime
import os

# Basit motion tracking sınıfı
class SimpleMotionTracker:
    def __init__(self, roi_bbox=[235, 1010, 780, 1241]):
        self.roi_bbox = roi_bbox
        self.previous_frame = None
        self.motion_threshold = 1000  # Pixel threshold
        self.motion_events = []
        
    def detect_motion(self, frame):
        """Basit motion detection"""
        # ROI crop with dynamic scaling
        x1, y1, x2, y2 = self.roi_bbox
        frame_height, frame_width = frame.shape[:2]
        
        # Dynamic ROI scaling for different camera resolutions
        # Original ROI was designed for 1080x1440, adapt to current frame
        scale_x = frame_width / 1080
        scale_y = frame_height / 1440
        
        # Scale ROI coordinates
        scaled_x1 = max(0, int(x1 * scale_x))
        scaled_y1 = max(0, int(y1 * scale_y))
        scaled_x2 = min(frame_width, int(x2 * scale_x))
        scaled_y2 = min(frame_height, int(y2 * scale_y))
        
        # Ensure ROI is valid
        if scaled_x2 <= scaled_x1 or scaled_y2 <= scaled_y1:
            # Use center portion if scaling fails
            scaled_x1, scaled_y1 = frame_width//4, frame_height//4
            scaled_x2, scaled_y2 = 3*frame_width//4, 3*frame_height//4
        
        roi_frame = frame[scaled_y1:scaled_y2, scaled_x1:scaled_x2]
        
        if roi_frame.size == 0:
            return False, []
        
        # Grayscale
        gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        
        # İlk frame ise, reference frame olarak sakla
        if self.previous_frame is None:
            self.previous_frame = gray
            return False, []
        
        # Frame difference
        frame_diff = cv2.absdiff(self.previous_frame, gray)
        thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)
        
        # Contour bulma
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        motion_detected = False
        motion_areas = []
        
        for contour in contours:
            if cv2.contourArea(contour) > self.motion_threshold:
                motion_detected = True
                x, y, w, h = cv2.boundingRect(contour)
                # ROI koordinatlarına göre ayarla
                motion_areas.append((x1 + x, y1 + y, x1 + x + w, y1 + y + h))
        
        # Previous frame güncelle
        self.previous_frame = gray
        
        # Motion event kaydet
        if motion_detected:
            event = {
                'timestamp': time.time(),
                'areas': motion_areas,
                'total_area': sum(cv2.contourArea(c) for c in contours if cv2.contourArea(c) > self.motion_threshold)
            }
            self.motion_events.append(event)
            
            # Son 10 event'i sakla
            if len(self.motion_events) > 10:
                self.motion_events.pop(0)
        
        return motion_detected, motion_areas

def test_camera_motion_tracking():
    """Test kamerası ile motion tracking"""
    print("📹 Test Kamerası Motion Tracking Demo")
    print("=" * 50)
    
    # Kamera başlat
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Kamera açılamadı!")
        return
    
    # Kamera ayarları
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # Motion tracker
    tracker = SimpleMotionTracker()
    
    print("📋 Demo Kontrolleri:")
    print("   'q' - Çıkış")
    print("   's' - Anlık frame kaydet")
    print("   'r' - Motion tracker reset")
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️  Frame okunamadı!")
                break
            
            frame_count += 1
            
            # Motion detection
            motion_detected, motion_areas = tracker.detect_motion(frame)
            
            # ROI çiz
            x1, y1, x2, y2 = tracker.roi_bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, f"ROI: {x2-x1}x{y2-y1}", 
                       (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Motion areas çiz
            if motion_detected:
                for area in motion_areas:
                    mx1, my1, mx2, my2 = area
                    cv2.rectangle(frame, (mx1, my1), (mx2, my2), (0, 255, 0), 3)
                    cv2.putText(frame, "MOTION DETECTED!", 
                               (mx1, my1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # FPS hesapla
            elapsed_time = time.time() - start_time
            fps = frame_count / elapsed_time if elapsed_time > 0 else 0
            
            # Overlay bilgileri
            cv2.putText(frame, f"FPS: {fps:.1f}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            cv2.putText(frame, f"Frame: {frame_count}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.putText(frame, f"Motion Events: {len(tracker.motion_events)}", 
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            motion_status = "MOTION" if motion_detected else "STATIC"
            color = (0, 255, 0) if motion_detected else (255, 255, 255)
            cv2.putText(frame, f"Status: {motion_status}", 
                       (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Zaman
            current_time = datetime.now().strftime("%H:%M:%S")
            cv2.putText(frame, current_time, 
                       (frame.shape[1]-150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Görüntüyü göster
            cv2.imshow('Test Camera Motion Tracking Demo', frame)
            
            # Klavye kontrolü
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                save_frame(frame, frame_count)
            elif key == ord('r'):
                tracker.previous_frame = None
                tracker.motion_events.clear()
                print("🔄 Motion tracker reset edildi!")
    
    except KeyboardInterrupt:
        print("\\n⏹️  Demo durduruldu!")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        
        # Final rapor
        print("\\n📊 DEMO RAPORU")
        print("=" * 30)
        print(f"⏱️  Süre: {elapsed_time:.1f} saniye")
        print(f"📹 Toplam frame: {frame_count}")
        print(f"🎯 Ortalama FPS: {fps:.1f}")
        print(f"🚀 Motion events: {len(tracker.motion_events)}")
        
        if tracker.motion_events:
            total_motion_area = sum(event['total_area'] for event in tracker.motion_events)
            print(f"📐 Toplam motion area: {total_motion_area:.0f} piksel²")
        
        print("✅ Demo tamamlandı!")

def save_frame(frame, frame_count):
    """Frame kaydet"""
    output_dir = "output/demo_frames"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"demo_frame_{frame_count}_{timestamp}.jpg"
    filepath = os.path.join(output_dir, filename)
    
    cv2.imwrite(filepath, frame)
    print(f"📷 Frame kaydedildi: {filename}")

def simulate_rtsp_demo():
    """RTSP benzeri demo (test görüntüsü ile)"""
    print("🎬 RTSP Demo Simülasyonu")
    print("=" * 40)
    
    # Test görüntüsünü yükle
    test_image = "data/fpi.jpeg"
    if not os.path.exists(test_image):
        print(f"❌ Test görüntüsü bulunamadı: {test_image}")
        return
    
    frame = cv2.imread(test_image)
    
    # ROI gösterimi
    roi_bbox = [235, 1010, 780, 1241]
    x1, y1, x2, y2 = roi_bbox
    
    # Demo frame oluştur
    demo_frame = frame.copy()
    
    # ROI çiz
    cv2.rectangle(demo_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
    cv2.putText(demo_frame, f"ROI: {x2-x1}x{y2-y1}", 
               (x1, y1-20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    # Simüle edilmiş metal detection
    cv2.rectangle(demo_frame, (400, 1100), (600, 1200), (0, 255, 0), 3)
    cv2.putText(demo_frame, "METAL DETECTED", 
               (410, 1090), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    # 3D tracking bilgileri
    cv2.putText(demo_frame, "3D Position: (500, 1150, 45)", 
               (410, 1070), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(demo_frame, "Rotation: (2.1°, -1.5°, 0.8°)", 
               (410, 1050), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    # Motion event simülasyonu
    cv2.arrowedLine(demo_frame, (500, 1150), (500, 1100), (255, 0, 255), 3)
    cv2.putText(demo_frame, "PICKUP DETECTED!", 
               (420, 1030), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
    
    # Demo bilgileri
    cv2.putText(demo_frame, "RTSP 3D Motion Tracking Demo", 
               (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    cv2.putText(demo_frame, "Press any key to continue...", 
               (10, frame.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # Göster
    cv2.imshow('RTSP 3D Motion Tracking Demo', demo_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # Demo frame kaydet
    output_dir = "output/demo_frames"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    demo_path = os.path.join(output_dir, f"rtsp_demo_{timestamp}.jpg")
    cv2.imwrite(demo_path, demo_frame)
    print(f"📷 Demo frame kaydedildi: {demo_path}")

def main():
    """Ana demo fonksiyonu"""
    print("🎬 RTSP Motion Tracking Demo Seçenekleri")
    print("=" * 50)
    
    print("1. 📹 Test Kamerası ile Real-time Motion Tracking")
    print("2. 🎭 RTSP Demo Simülasyonu (Test görüntüsü ile)")
    print("3. 📊 Her ikisini de çalıştır")
    
    choice = input("\\nSeçiminizi yapın (1-3): ").strip()
    
    if choice == '1':
        test_camera_motion_tracking()
        
    elif choice == '2':
        simulate_rtsp_demo()
        
    elif choice == '3':
        simulate_rtsp_demo()
        print("\\n" + "="*50)
        input("Real-time demo için herhangi bir tuşa basın...")
        test_camera_motion_tracking()
        
    else:
        print("❌ Geçersiz seçim!")

if __name__ == "__main__":
    main()

"""
RTSP Connection Test
IP kamera bağlantısını test eder
"""

import cv2
import time
from datetime import datetime

def test_rtsp_connection():
    """RTSP bağlantısını test et"""
    rtsp_url = "rtsp://admin:HeysemAI246@192.168.150.59"
    
    print("📡 RTSP Bağlantı Testi")
    print("=" * 40)
    print(f"🔗 URL: {rtsp_url}")
    print("⏳ Bağlantı kuruluyor...")
    
    # RTSP bağlantısı
    cap = cv2.VideoCapture(rtsp_url)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    if not cap.isOpened():
        print("❌ RTSP bağlantısı BAŞARISIZ!")
        print("\n🔧 Kontrol edilecekler:")
        print("   1. IP adresi doğru mu? (192.168.150.59)")
        print("   2. Kullanıcı adı doğru mu? (admin)")
        print("   3. Şifre doğru mu? (HeysemAI246)")
        print("   4. Kamera açık mı?")
        print("   5. Ağ bağlantısı var mı?")
        print("   6. Port (554) açık mı?")
        return False
    
    print("✅ RTSP bağlantısı BAŞARILI!")
    
    # İlk frame'i test et
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Frame okunamıyor!")
        cap.release()
        return False
    
    print(f"📺 Frame boyutu: {frame.shape[1]}x{frame.shape[0]}")
    print("📋 Test kontrolleri:")
    print("   'q' - Çıkış")
    print("   's' - Frame kaydet")
    
    # Test görüntüleme
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️ Frame okunamadı!")
                break
            
            frame_count += 1
            
            # FPS hesapla
            elapsed = time.time() - start_time
            if elapsed > 0:
                fps = frame_count / elapsed
            else:
                fps = 0
            
            # Bilgileri frame'e ekle
            timestamp = datetime.now().strftime("%H:%M:%S")
            cv2.putText(frame, f"RTSP Test - FPS: {fps:.1f}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"Frame: {frame_count}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, timestamp, 
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, "IP Camera RTSP Live", 
                       (frame.shape[1]-200, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            # Göster
            cv2.imshow('RTSP IP Camera Test', frame)
            
            # Kontrol
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"rtsp_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(f"output/{filename}", frame)
                print(f"📷 Frame kaydedildi: {filename}")
    
    except KeyboardInterrupt:
        print("\n⏹️ Test durduruldu!")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        
        # Test özeti
        elapsed = time.time() - start_time
        avg_fps = frame_count / elapsed if elapsed > 0 else 0
        
        print("\n📊 RTSP TEST ÖZETİ")
        print("=" * 40)
        print(f"⏱️ Test süresi: {elapsed:.1f} saniye")
        print(f"📹 Toplam frame: {frame_count}")
        print(f"🎯 Ortalama FPS: {avg_fps:.1f}")
        print("✅ Test tamamlandı!")
    
    return True

if __name__ == "__main__":
    test_rtsp_connection()

"""
RTSP Kamera Setup ve Test Aracı
Bu script RTSP kamera bağlantısını test eder ve motion tracking sistemini başlatır.
"""

import cv2
import os
import sys
import time
from datetime import datetime
from typing import Optional, Tuple

from motion_tracking_config import MotionTrackingConfig, generate_rtsp_url, get_rtsp_profile
from rtsp_realtime_3d_tracker import RTSPRealtime3DTracker


class RTSPSetupWizard:
    """RTSP kurulum sihirbazı"""
    
    def __init__(self):
        self.config = MotionTrackingConfig()
        
    def run_setup_wizard(self) -> Optional[RTSPRealtime3DTracker]:
        """Kurulum sihirbazını çalıştır"""
        print("🔧 RTSP Metal Detection Setup Sihirbazı")
        print("=" * 60)
        
        # Kamera türü seçimi
        camera_brand = self._select_camera_brand()
        
        # Bağlantı bilgileri alma
        connection_info = self._get_connection_info(camera_brand)
        
        # RTSP URL oluştur
        rtsp_url = self._generate_rtsp_url(connection_info, camera_brand)
        
        # Bağlantı testi
        if not self._test_rtsp_connection(rtsp_url):
            return None
        
        # ROI ayarları
        roi_bbox = self._setup_roi(rtsp_url)
        
        # Motion tracking ayarları
        self._setup_motion_tracking()
        
        # Tracker oluştur
        tracker = RTSPRealtime3DTracker(
            rtsp_url=rtsp_url,
            roi_bbox=roi_bbox,
            output_dir="output/rtsp_3d_tracking"
        )
        
        # Konfigürasyonu kaydet
        self._save_setup_config(rtsp_url, roi_bbox, camera_brand)
        
        print("\\n✅ RTSP Motion Tracking sistemi hazır!")
        return tracker
    
    def _select_camera_brand(self) -> str:
        """Kamera markası seçimi"""
        print("\\n📹 Kamera Markası Seçimi:")
        print("1. Hikvision")
        print("2. Dahua") 
        print("3. Axis")
        print("4. Generic/Diğer")
        
        while True:
            choice = input("\\nKamera markasını seçin (1-4): ").strip()
            
            brand_map = {
                '1': 'hikvision',
                '2': 'dahua', 
                '3': 'axis',
                '4': 'generic'
            }
            
            if choice in brand_map:
                return brand_map[choice]
            else:
                print("❌ Geçersiz seçim! Lütfen 1-4 arası bir sayı girin.")
    
    def _get_connection_info(self, camera_brand: str) -> dict:
        """Bağlantı bilgilerini al"""
        print(f"\\n🔗 {camera_brand.title()} Kamera Bağlantı Bilgileri:")
        
        # IP adresi
        while True:
            ip = input("IP Adresi (örn: 192.168.1.100): ").strip()
            if self._validate_ip(ip):
                break
            else:
                print("❌ Geçersiz IP adresi formatı!")
        
        # Kullanıcı adı ve şifre
        username = input("Kullanıcı Adı (varsayılan: admin): ").strip() or "admin"
        password = input("Şifre: ").strip()
        
        # Port
        default_port = 554
        port_input = input(f"Port (varsayılan: {default_port}): ").strip()
        port = int(port_input) if port_input else default_port
        
        # Stream path (sadece generic için)
        stream_path = "live"
        if camera_brand == "generic":
            stream_path = input("Stream Path (varsayılan: live): ").strip() or "live"
        
        return {
            'ip': ip,
            'username': username,
            'password': password,
            'port': port,
            'stream_path': stream_path
        }
    
    def _validate_ip(self, ip: str) -> bool:
        """IP adresi validasyonu"""
        try:
            parts = ip.split('.')
            if len(parts) != 4:
                return False
            for part in parts:
                if not (0 <= int(part) <= 255):
                    return False
            return True
        except ValueError:
            return False
    
    def _generate_rtsp_url(self, connection_info: dict, camera_brand: str) -> str:
        """RTSP URL oluştur"""
        rtsp_url = generate_rtsp_url(
            ip=connection_info['ip'],
            username=connection_info['username'],
            password=connection_info['password'],
            port=connection_info['port'],
            camera_brand=camera_brand,
            stream_path=connection_info.get('stream_path', 'live')
        )
        
        print(f"\\n📡 Oluşturulan RTSP URL: {rtsp_url}")
        return rtsp_url
    
    def _test_rtsp_connection(self, rtsp_url: str) -> bool:
        """RTSP bağlantısını test et"""
        print("\\n🔍 RTSP Bağlantısı Test Ediliyor...")
        
        cap = cv2.VideoCapture(rtsp_url)
        
        if not cap.isOpened():
            print("❌ RTSP bağlantısı kurulamadı!")
            print("\\n🔧 Olası Çözümler:")
            print("   • IP adresi ve port numarasını kontrol edin")
            print("   • Kullanıcı adı ve şifre doğru mu kontrol edin")
            print("   • Kamera açık ve erişilebilir durumda mı kontrol edin")
            print("   • Firewall ayarlarını kontrol edin")
            return False
        
        # İlk frame'i almaya çalış
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            print("❌ RTSP stream'den frame alınamadı!")
            return False
        
        print(f"✅ RTSP bağlantısı başarılı! Frame boyutu: {frame.shape}")
        return True
    
    def _setup_roi(self, rtsp_url: str) -> Tuple[int, int, int, int]:
        """ROI ayarları"""
        print("\\n🎯 ROI (Region of Interest) Ayarları:")
        print("1. Varsayılan ROI kullan")
        print("2. Manuel ROI gir")
        print("3. Kameradan canlı ROI seç")
        
        while True:
            choice = input("\\nROI seçeneğini belirleyin (1-3): ").strip()
            
            if choice == '1':
                roi_bbox = tuple(self.config.default_roi)
                print(f"✅ Varsayılan ROI: {roi_bbox}")
                return roi_bbox
                
            elif choice == '2':
                return self._manual_roi_input()
                
            elif choice == '3':
                return self._live_roi_selection(rtsp_url)
                
            else:
                print("❌ Geçersiz seçim! Lütfen 1-3 arası bir sayı girin.")
    
    def _manual_roi_input(self) -> Tuple[int, int, int, int]:
        """Manuel ROI girişi"""
        print("\\n📐 Manuel ROI Koordinatları:")
        print("Format: x1,y1,x2,y2 (sol-üst x, sol-üst y, sağ-alt x, sağ-alt y)")
        
        while True:
            roi_input = input("ROI koordinatları: ").strip()
            try:
                coords = [int(x.strip()) for x in roi_input.split(',')]
                if len(coords) == 4 and coords[0] < coords[2] and coords[1] < coords[3]:
                    roi_bbox = tuple(coords)
                    print(f"✅ ROI ayarlandı: {roi_bbox}")
                    return roi_bbox
                else:
                    print("❌ Geçersiz koordinatlar! x1 < x2 ve y1 < y2 olmalı.")
            except ValueError:
                print("❌ Geçersiz format! Örnek: 100,200,500,600")
    
    def _live_roi_selection(self, rtsp_url: str) -> Tuple[int, int, int, int]:
        """Canlı ROI seçimi"""
        print("\\n📹 Canlı ROI seçimi başlatılıyor...")
        print("🖱️  Mouse ile dikdörtgen çizip ROI seçin, sonra herhangi bir tuşa basın.")
        
        cap = cv2.VideoCapture(rtsp_url)
        
        if not cap.isOpened():
            print("❌ Kamera açılamadı, varsayılan ROI kullanılacak.")
            return tuple(self.config.default_roi)
        
        # İlk frame'i al
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            print("❌ Frame alınamadı, varsayılan ROI kullanılacak.")
            return tuple(self.config.default_roi)
        
        # ROI seçimi
        roi = cv2.selectROI("ROI Seçimi - Mouse ile dikdörtgen çizin", frame, False)
        cv2.destroyAllWindows()
        
        if roi[2] > 0 and roi[3] > 0:  # Geçerli ROI seçildi
            roi_bbox = (int(roi[0]), int(roi[1]), int(roi[0] + roi[2]), int(roi[1] + roi[3]))
            print(f"✅ ROI seçildi: {roi_bbox}")
            return roi_bbox
        else:
            print("⚠️  ROI seçilmedi, varsayılan ROI kullanılacak.")
            return tuple(self.config.default_roi)
    
    def _setup_motion_tracking(self):
        """Motion tracking ayarları"""
        print("\\n🚀 Motion Tracking Ayarları:")
        print("1. Varsayılan ayarları kullan")
        print("2. Hassasiyet seviyesi seç")
        print("3. Detaylı ayarlar")
        
        while True:
            choice = input("\\nAyar seçeneğini belirleyin (1-3): ").strip()
            
            if choice == '1':
                print("✅ Varsayılan motion tracking ayarları kullanılacak.")
                break
                
            elif choice == '2':
                self._setup_sensitivity()
                break
                
            elif choice == '3':
                self._setup_detailed_motion_settings()
                break
                
            else:
                print("❌ Geçersiz seçim! Lütfen 1-3 arası bir sayı girin.")
    
    def _setup_sensitivity(self):
        """Hassasiyet ayarları"""
        print("\\n📊 Motion Tracking Hassasiyeti:")
        print("1. Çok Yüksek (3px) - En hassas")
        print("2. Yüksek (8px) - Hassas")
        print("3. Orta (15px) - Dengeli")
        print("4. Düşük (25px) - Az hassas")
        print("5. Çok Düşük (40px) - En az hassas")
        
        while True:
            choice = input("\\nHassasiyet seviyesini seçin (1-5): ").strip()
            
            sensitivity_map = {
                '1': 'very_high',
                '2': 'high',
                '3': 'medium',
                '4': 'low',
                '5': 'very_low'
            }
            
            if choice in sensitivity_map:
                self.config.set_motion_sensitivity(sensitivity_map[choice])
                print(f"✅ Hassasiyet: {self.config.get_motion_sensitivity()}")
                break
            else:
                print("❌ Geçersiz seçim! Lütfen 1-5 arası bir sayı girin.")
    
    def _setup_detailed_motion_settings(self):
        """Detaylı motion ayarları"""
        print("\\n⚙️ Detaylı Motion Tracking Ayarları:")
        
        # Motion threshold
        current_motion = self.config.motion_threshold
        motion_input = input(f"Hareket Eşiği - piksel (mevcut: {current_motion}): ").strip()
        if motion_input:
            try:
                self.config.motion_threshold = float(motion_input)
            except ValueError:
                print("⚠️  Geçersiz değer, mevcut ayar korundu.")
        
        # Rotation threshold
        current_rotation = self.config.rotation_threshold
        rotation_input = input(f"Rotasyon Eşiği - radyan (mevcut: {current_rotation:.3f}): ").strip()
        if rotation_input:
            try:
                self.config.rotation_threshold = float(rotation_input)
            except ValueError:
                print("⚠️  Geçersiz değer, mevcut ayar korundu.")
        
        # Pickup threshold
        current_pickup = self.config.pickup_threshold
        pickup_input = input(f"Pickup Eşiği - piksel (mevcut: {current_pickup}): ").strip()
        if pickup_input:
            try:
                self.config.pickup_threshold = float(pickup_input)
            except ValueError:
                print("⚠️  Geçersiz değer, mevcut ayar korundu.")
        
        print("✅ Detaylı ayarlar güncellendi.")
    
    def _save_setup_config(self, rtsp_url: str, roi_bbox: Tuple[int, int, int, int], camera_brand: str):
        """Kurulum konfigürasyonunu kaydet"""
        # Config klasörü oluştur
        config_dir = "config"
        if not os.path.exists(config_dir):
            os.makedirs(config_dir)
        
        # Setup bilgilerini kaydet
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        setup_config = {
            'setup_info': {
                'timestamp': timestamp,
                'rtsp_url': rtsp_url,
                'camera_brand': camera_brand,
                'roi_bbox': roi_bbox
            },
            'motion_config': self.config.to_dict()
        }
        
        setup_path = os.path.join(config_dir, f"rtsp_setup_{timestamp}.json")
        
        import json
        with open(setup_path, 'w', encoding='utf-8') as f:
            json.dump(setup_config, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Kurulum konfigürasyonu kaydedildi: {setup_path}")


def quick_rtsp_test(ip: str, username: str = "admin", password: str = "admin"):
    """Hızlı RTSP test fonksiyonu"""
    print(f"🚀 Hızlı RTSP Test: {ip}")
    
    # URL oluştur
    rtsp_url = generate_rtsp_url(ip, username, password, camera_brand="generic")
    print(f"📡 Test URL: {rtsp_url}")
    
    # Bağlantı testi
    cap = cv2.VideoCapture(rtsp_url)
    
    if not cap.isOpened():
        print("❌ Bağlantı başarısız!")
        return False
    
    ret, frame = cap.read()
    cap.release()
    
    if ret:
        print(f"✅ Bağlantı başarılı! Frame: {frame.shape}")
        
        # Hızlı görüntü kaydet
        output_dir = "output/rtsp_test"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        test_image_path = os.path.join(output_dir, f"rtsp_test_{timestamp}.jpg")
        cv2.imwrite(test_image_path, frame)
        print(f"📷 Test görüntüsü kaydedildi: {test_image_path}")
        
        return True
    else:
        print("❌ Frame alınamadı!")
        return False


def main():
    """Ana fonksiyon"""
    print("📡 RTSP Metal Detection Kurulum ve Test Sistemi")
    print("=" * 70)
    
    print("Seçenekler:")
    print("1. 🔧 Tam Kurulum Sihirbazı (Önerilen)")
    print("2. ⚡ Hızlı RTSP Test")
    print("3. 📹 Test Kamerası ile Demo")
    print("4. 📋 Konfigürasyon Yönetimi")
    
    choice = input("\\nSeçiminizi yapın (1-4): ").strip()
    
    if choice == '1':
        # Tam kurulum sihirbazı
        wizard = RTSPSetupWizard()
        tracker = wizard.run_setup_wizard()
        
        if tracker:
            print("\\n🚀 RTSP Motion Tracking Başlatılıyor...")
            try:
                tracker.start_rtsp_tracking(display_results=True, record_video=False)
            except KeyboardInterrupt:
                print("\\n✅ Sistem durduruldu.")
        
    elif choice == '2':
        # Hızlı RTSP test
        ip = input("🔗 RTSP Kamera IP Adresi: ").strip()
        username = input("👤 Kullanıcı Adı (varsayılan: admin): ").strip() or "admin"
        password = input("🔒 Şifre: ").strip()
        
        success = quick_rtsp_test(ip, username, password)
        
        if success:
            print("\\n✅ RTSP test başarılı! Tam sistemi çalıştırmak için seçenek 1'i kullanın.")
        
    elif choice == '3':
        # Test kamerası ile demo
        print("📹 Test kamerası ile demo başlatılıyor...")
        
        # Varsayılan tracker oluştur
        tracker = RTSPRealtime3DTracker(
            rtsp_url="test_camera_0",
            roi_bbox=[235, 1010, 780, 1241]
        )
        
        try:
            tracker.start_test_camera_tracking(camera_id=0)
        except KeyboardInterrupt:
            print("\\n✅ Demo durduruldu.")
        
    elif choice == '4':
        # Konfigürasyon yönetimi
        print("📋 Konfigürasyon Yönetimi")
        print("1. Varsayılan konfigürasyon oluştur")
        print("2. Konfigürasyon dosyasını görüntüle")
        
        config_choice = input("\\nSeçim (1-2): ").strip()
        
        if config_choice == '1':
            from motion_tracking_config import create_default_config
            config = create_default_config("config/motion_tracking_config.json")
            config.print_config_summary()
            
        elif config_choice == '2':
            config_path = "config/motion_tracking_config.json"
            if os.path.exists(config_path):
                config = MotionTrackingConfig()
                config.load_from_file(config_path)
                config.print_config_summary()
            else:
                print(f"❌ Konfigürasyon dosyası bulunamadı: {config_path}")
    
    else:
        print("❌ Geçersiz seçim!")


if __name__ == "__main__":
    main()

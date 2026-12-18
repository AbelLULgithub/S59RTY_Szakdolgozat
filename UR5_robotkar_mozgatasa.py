import math
import time
import cv2
import numpy as np
import os
import json
import pytesseract
from datetime import datetime
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

# Tesseract OCR motor elérési útja Windows alatt
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def okos_szoveg_kereso(img):
   
    img_large = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img_large, cv2.COLOR_BGR2GRAY)

    # Adaptív küszöbölés a fény- és árnyékkülönbségek kiszűrésére
    adapt = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 21, 10
    )

    # Morfológia: Vízszintesen összekötjük az egymás melletti betűket
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    szoveg_blokkok = cv2.morphologyEx(adapt, cv2.MORPH_CLOSE, kernel)

    konturok, _ = cv2.findContours(szoveg_blokkok, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    custom_config = r'--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789SN:'

    for cnt in konturok:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw > 60 and bh > 8 and (bw / bh) > 2.0:
            pad = 6
            y1, y2 = max(0, y - pad), min(gray.shape[0], y + bh + pad)
            x1, x2 = max(0, x - pad), min(gray.shape[1], x + bw + pad)
            
            kivagott_resz = gray[y1:y2, x1:x2]
            _, thresh_ocr = cv2.threshold(kivagott_resz, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            szoveg = pytesseract.image_to_string(thresh_ocr, config=custom_config).strip()
            if "SN:" in szoveg or (len(szoveg) >= 7 and any(c.isdigit() for c in szoveg)):
                return szoveg

    # Biztonsági tartalék leolvasás a teljes adaptív képre
    teljes_szoveg = pytesseract.image_to_string(adapt, config=r'--oem 3 --psm 11 -c tessedit_char_whitelist=0123456789SN:').strip()
    for sor in teljes_szoveg.split('\n'):
        if "SN:" in sor.strip():
            return sor.strip()

    return None

def kep_lekerese(sim, kamera_handle):

    img, res = sim.getVisionSensorImg(kamera_handle)
    image = np.frombuffer(img, dtype=np.uint8).reshape(res[1], res[0], 3)
    image = cv2.flip(image, 0)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image

def kimenet_mentese_es_kategorizalasa(pufferelt_kepek, serial_number, teljes_ido, ocr_idok):

    if serial_number:
        tiszta_sn = "".join(c for c in serial_number if c.isalnum())
    else:
        tiszta_sn = f"ISMERETLEN_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    gyoker_mappa = os.path.dirname(os.path.abspath(__file__))
    cel_mappa = os.path.join(gyoker_mappa, "kimenet", tiszta_sn)
    os.makedirs(cel_mappa, exist_ok=True)

    print(f"\n Képek elmentése a célmappába: {cel_mappa}")

    mentett_fajlok = []
    for fajlnev, img_matrix in pufferelt_kepek.items():
        kimeneti_utvonal = os.path.join(cel_mappa, fajlnev)
        is_success, im_buf_arr = cv2.imencode(".jpg", img_matrix)
        if is_success:
            im_buf_arr.tofile(kimeneti_utvonal)
            mentett_fajlok.append(fajlnev)
            print(f"    Mentve: {fajlnev}")

    # Metaadat JSON mentése (kibővítve a teljesítmény-statisztikákkal)
    metaadat = {
        "unit_serial_number": serial_number if serial_number else "N/A",
        "folder_name": tiszta_sn,
        "status": "OK" if serial_number else "SN_NOT_FOUND",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "performance": {
            "total_cycle_time_seconds": round(teljes_ido, 2),
            "ocr_processing_times_seconds": {k: round(v, 3) for k, v in ocr_idok.items()}
        },
        "saved_images": mentett_fajlok
    }

    with open(os.path.join(cel_mappa, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metaadat, f, indent=4, ensure_ascii=False)

    print(" Metaadatok és futási idők rögzítve: metadata.json")
    return cel_mappa

def main():
    print("Csatlakozás a szimulátorhoz...")
    client = RemoteAPIClient()
    sim = client.getObject('sim')
    
    # Motorok megkeresése
    utvonalak = [
        '/UR5/joint',
        '/UR5/joint/link/joint',
        '/UR5/joint/link/joint/link/joint',
        '/UR5/joint/link/joint/link/joint/link/joint',
        '/UR5/joint/link/joint/link/joint/link/joint/link/joint',
        '/UR5/joint/link/joint/link/joint/link/joint/link/joint/link/joint'
    ]
    
    motorok = []
    for utvonal in utvonalak:
        try:
            handle = sim.getObject(utvonal)
            motorok.append(handle)
        except:
            print(f"Hiba: Nem találom ezt a motort: {utvonal}")
            
    if len(motorok) < 6:
        return

    # Kamera megkeresése
    try:
        kamera = sim.getObject('/UR5/Vision_sensor')
    except:
        print("Hiba: Nem találom a kamerát!")
        return

    # MÉRÉS KEZDETE: Rendszeridő rögzítése
    teljes_ciklus_kezdet = time.time()

    # ==========================================
    # 0. LÉPÉS: TELJES NULLÁZÁS
    # ==========================================
    print("\n0. Lépés: Robot nullázása...")
    for motor in motorok:
        sim.setJointTargetPosition(motor, 0.0)
    time.sleep(3)
    
    # ==========================================
    # NÉZETEK DEFINIÁLÁSA
    # ==========================================
    nezetek = [
        {
            "nev": "1_felulnezet.jpg",
            "leiras": "Felülnézet",
            "zoom": 41.0,
            "szogek": [0.0, 15.0, 26.0, 50.0, -90.0, 0.0]
        },
        {
            "nev": "2_jobb_oldalnezet.jpg",
            "leiras": "Jobb oldalnézet",
            "zoom": 50.0,
            "szogek": [-57.0, 45.0, 45.0, 58.0, -65.0, 105.0]
        },
        {
            "nev": "3_bal_oldalnezet.jpg",
            "leiras": "Bal oldalnézet",
            "zoom": 64.0,
            "szogek": [50.0, 50.0, 45.0, 54.0, -130.0, 70.0]
        },
        {
            "nev": "4_elolnezet.jpg",
            "leiras": "Elölnézet (visszanéző)",
            "zoom": 125.0,
            "szogek": [-1.0, 67.0, 30.0, 50.0, -90.0, 90.0]
        }
    ]
    
    pufferelt_kepek = {}
    detektalt_sn = None
    ocr_feldolgozasi_idok = {} # Szótár az OCR mérések tárolására

    # ==========================================
    # FOLYAMAT VÉGREHAJTÁSA VÉGIG A NÉZETEKEN
    # ==========================================
    for i, nezet in enumerate(nezetek, 1):
        print(f"\n{i}. Lépés: {nezet['leiras']} felvétele (Zoom: {nezet['zoom']}°)...")
        
        sim.setObjectFloatParam(kamera, 1004, math.radians(nezet['zoom']))
        
        for j in range(6):
            sim.setJointTargetPosition(motorok[j], math.radians(nezet['szogek'][j]))
        
        time.sleep(8) 
        
        img_matrix = kep_lekerese(sim, kamera)
        pufferelt_kepek[nezet['nev']] = img_matrix
        print(f"    Kép rögzítve a memóriában: {nezet['nev']}")

        if not detektalt_sn:
            # OCR MÉRÉS KEZDETE
            ocr_kezdet = time.time()
            eredmeny = okos_szoveg_kereso(img_matrix)
            ocr_vege = time.time()
            
            # OCR feldolgozási idő kiszámítása és mentése
            eltelt_ocr_ido = ocr_vege - ocr_kezdet
            ocr_feldolgozasi_idok[nezet['nev']] = eltelt_ocr_ido
            print(f"   ️ OCR elemzés ideje: {eltelt_ocr_ido:.3f} s")

            if eredmeny:
                print(f"    SZÉRIASZÁM DETEKTÁLVA: '{eredmeny}' ({nezet['leiras']})")
                detektalt_sn = eredmeny
            else:
                print("    Ezen a nézeten nincs felismerhető szériaszám.")

    # ==========================================
    # BEFEJEZÉS: VISSZAÁLLÁS ÉS KATEGORIZÁLT MENTÉS
    # ==========================================
    print("\nUtolsó lépés: Visszaállás alaphelyzetbe...")
    for motor in motorok:
        sim.setJointTargetPosition(motor, 0.0)
        
    time.sleep(3) 

    # MÉRÉS VÉGE: Teljes ciklusidő kiszámítása
    teljes_ciklus_vege = time.time()
    teljes_ido = teljes_ciklus_vege - teljes_ciklus_kezdet

    # Képek mentése a szériaszám szerinti mappába, idők átadásával
    mentett_mappa = kimenet_mentese_es_kategorizalasa(pufferelt_kepek, detektalt_sn, teljes_ido, ocr_feldolgozasi_idok)

    print("\n" + "=" * 55)
    if detektalt_sn:
        print(f" SIKERES CELLA ELLENŐRZÉS! Unit azonosító: '{detektalt_sn}'")
    else:
        print("️ FIGYELMEZTETÉS: Egyik nézeten sem sikerült azonosítani a szériaszámot.")
    
    print(f"️ Teljes vizsgáló ciklus ideje: {teljes_ido:.2f} másodperc")
    print(f" Mentés helye: {mentett_mappa}")
    print("=" * 55)

if __name__ == "__main__":
    main()

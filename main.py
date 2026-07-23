import cv2
import numpy as np
import threading
import time

from elastic_buffer import ElasticBuffer
from foveal_blender import FovealBlender
from ganglion_filter import GanglionFilter

CAPTURE_MODE = 'VIDEO' # VIDEO ou CAM

class AsyncCapture:
    def __init__(self, src=0, buffer: ElasticBuffer = None):
        self.cap = cv2.VideoCapture(src)
        
        # Demande explicite des 120 fps au driver
        self.cap.set(cv2.CAP_PROPS_FPS, 120)
        
        self.buffer = buffer
        self.running = True
        self.latest_frame = None
        self.lock = threading.Lock()
        
        # Démarrage du thread de capture
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
    
    def _update(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                # 1. Sauvegarde thread-safe pour la voie fovéale (temps-réel)
                with self.lock:
                    self.latest_frame = frame.copy()
                # 2. Écriture dans le ring buffer pour la périphérie
                # (L'ElasticBuffer gère son propre pointeur, c'est thread-safe avec 1 seul writer)
                if self.buffer is not None:
                    self.buffer.write_frame(frame)
    
    def get_latest_fovea(self):
        with self.lock:
            return self.latest_frame
    
    def stop(self):
        self.running = False
        self.thread.join()
        self.cap.release()
        
class VideoSimulator:
    """Module 1 (Mode Simulation) : Lit un fichier vidéo et simule un flux matériel à vitesse réelle."""
    def __init__(self, video_path: str, buffer=None):
        self.cap = cv2.VideoCapture(video_path)
        
        if not self.cap.isOpened():
            raise ValueError(f"Impossible de lire la vidéo : {video_path}")
            
        # Récupération du framerate d'origine de la vidéo
        self.video_fps = self.cap.get(cv2.CAP_PROP_FPS)
        if self.video_fps <= 0:
            self.video_fps = 120.0  # Fallback par défaut si la métadonnée est cassée
            
        # Calcul du temps exact que doit durer chaque frame
        self.frame_delay = 1.0 / self.video_fps
        
        self.buffer = buffer
        self.running = True
        self.latest_frame = None
        self.lock = threading.Lock()

        # Démarrage du thread de lecture simulée
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            start_time = time.time()
            
            ret, frame = self.cap.read()
            
            if not ret:
                # Fin de la vidéo : on la fait boucler (loop) pour pouvoir tester tranquillement
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            # 1. Sauvegarde thread-safe
            with self.lock:
                self.latest_frame = frame.copy()
            
            # 2. Écriture dans le ring buffer
            if self.buffer is not None:
                self.buffer.write_frame(frame)
                
            # 3. Le Métronome (Pacing)
            # On calcule combien de temps le traitement a pris, et on dort le temps restant
            # pour simuler l'attente physique de la frame suivante.
            process_time = time.time() - start_time
            sleep_time = self.frame_delay - process_time
            
            if sleep_time > 0:
                time.sleep(sleep_time)

    def get_latest_fovea(self):
        with self.lock:
            return self.latest_frame

    def stop(self):
        self.running = False
        self.thread.join()
        self.cap.release()

def main():
    # --- 1. Initialisation de l'Architecture ---
    # Pour 120fps, 240 frames = 2 secondes de buffer élastique
    # Remplacer les dimensions par la résolution native de la caméra.
    frame_shape = (1080, 1920, 3)
    buffer = ElasticBuffer(capacity=240, frame_shape=frame_shape)
    
    if CAPTURE_MODE == 'VIDEO':
        capture = VideoSimulator(video_path="./videos/grass.mp4", buffer=buffer)
    else:
        capture = AsyncCapture(src=0, buffer=buffer)
    
    print(f"Vidéo||Caméra chargée : {frame_shape[1]}x{frame_shape[0]} à {capture.video_fps} FPS")
    
    print("Démarage de la capture... (Attente du flux)")
    time.sleep(1.0) # laisse le temps à la caméra de s'initialiser
    
    # --- 2. Initialisation des Filtres Spaciaux ---
    # compression_factor=0.3 va bien flouter/dégrader la périphérie
    filter_ganglion = GanglionFilter(frame_shape=frame_shape, compression_factor=0.8)
    
    # falloff=0.08 crée une transition douce. fovea_radius en pixels.
    blender = FovealBlender(frame_shape=frame_shape, fovea_radius=300, falloff=0.08)
    
    # Initialisation pour le calcul de mouvement
    first_frame = capture.get_latest_fovea()
    prev_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
    # On sous-échantillonne fortement pour que l'estimation de mouvement soit instantannée
    prev_small = cv2.resize(prev_gray, (0,0), fx=0.25, fy=0.25)
    
    print("Pipeline en ligne. Appuyer sur 'q' pour quitter.")
    
    # --- 3. Boucle principale (Voie de Sortie) ---
    while True:
        start_time = time.time()
        
        # A. Récupération de la Fovéa (Temps réel)
        current_frame = capture.get_latest_fovea()
        if current_frame is None:
            continue
        
        # B. Estimation du mouvement global (Énergie Cinétique)
        curr_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        curr_small = cv2.resize(curr_gray, (0,0), fx=0.25, fy=0.25)
        
        # Un simple absdiff est ultra-rapide et suffit pour détecter une "secousse" ou un geste
        diff = cv2.absdiff(curr_small, prev_small)
        movement_mag = np.mean(diff)
        prev_small = curr_small
        
        # C. Lecture élastique (Voie Magnocellulaire)
        # Si mouvement_mag est élevé, la frame retournée 'ralentit'
        slow_frame = buffer.read_frame(movement_magnitude=movement_mag)
        
        # D. Dégradation Log-Polaire
        degraded_periphery = filter_ganglion.apply(slow_frame)

        # E. Fusion
        final_output = blender.blend(current_frame, degraded_periphery)

        # Affichage
        cv2.imshow("Foveated time dilation", final_output)
        
        # Calcul des FPS de rendu (indépendant des 120 fps de capture)
        fps = 1.0 / (time.time() - start_time)
        print(f"Rendu FPS: {fps:.1f} | Mouvement: {movement_mag:.1f}", end='\r')

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
    # Nettoyage
    capture.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
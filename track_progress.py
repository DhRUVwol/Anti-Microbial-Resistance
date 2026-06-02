import os
import time
from tqdm import tqdm

def track_progress():
    total_genomes = 7361
    out_dir = "data/fasta_full"
    
    print("Tracking FASTA download progress in the background...\n")
    
    # Initialize progress bar
    pbar = tqdm(total=total_genomes, desc="FASTA Downloads", unit="file")
    
    previous_count = 0
    
    try:
        while previous_count < total_genomes:
            if os.path.exists(out_dir):
                current_count = len([f for f in os.listdir(out_dir) if f.endswith(".fna")])
            else:
                current_count = 0
                
            if current_count > previous_count:
                pbar.update(current_count - previous_count)
                previous_count = current_count
                
            time.sleep(2)
            
    except KeyboardInterrupt:
        print("\nStopped tracking.")
    finally:
        pbar.close()

if __name__ == "__main__":
    track_progress()

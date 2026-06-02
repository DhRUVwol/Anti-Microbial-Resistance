import os
import time
from tqdm import tqdm

def track_amrfinder():
    in_dir = "data/fasta_full"
    out_dir = "data/amrfinder_outputs_full"
    
    if os.path.exists(in_dir):
        total_genomes = len([f for f in os.listdir(in_dir) if f.endswith(".fna")])
    else:
        total_genomes = 6977 # fallback
        
    print(f"Tracking AMRFinderPlus progress in the background...\nTotal Genomes to Process: {total_genomes}\n")
    
    pbar = tqdm(total=total_genomes, desc="AMRFinder TSVs Generated", unit="file")
    
    previous_count = 0
    
    try:
        while previous_count < total_genomes:
            if os.path.exists(out_dir):
                current_count = len([f for f in os.listdir(out_dir) if f.endswith(".tsv")])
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
    track_amrfinder()

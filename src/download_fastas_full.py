import os
import time
import requests
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

def download_genome(gid, out_dir):
    out_file = os.path.join(out_dir, f"{gid}.fna")
    
    # Check if already downloaded
    if os.path.exists(out_file) and os.path.getsize(out_file) > 0:
        return {"genome_id": gid, "download_status": "Success (Skipped)", "file_size": os.path.getsize(out_file)}
        
    # BV-BRC's FTP is deprecated, use the REST API
    url = f"https://www.bv-brc.org/api/genome_sequence/?eq(genome_id,{gid})&http_accept=application/dna+fasta"
    
    try:
        response = requests.get(url, timeout=30)
        if response.status_code == 200:
            content_length = len(response.content)
            # The API might return empty or just a newline if not found
            if content_length > 100: 
                with open(out_file, "wb") as f:
                    f.write(response.content)
                return {"genome_id": gid, "download_status": "Success", "file_size": content_length}
            else:
                return {"genome_id": gid, "download_status": "Failed (Empty file)", "file_size": 0}
        else:
            return {"genome_id": gid, "download_status": f"Failed (HTTP {response.status_code})", "file_size": 0}
    except Exception as e:
        return {"genome_id": gid, "download_status": f"Failed ({str(e)})", "file_size": 0}

def main():
    print("Starting Large-Scale FASTA Download...")
    out_dir = "data/fasta_full"
    os.makedirs(out_dir, exist_ok=True)
    
    with open("genome_ids_full.txt", "r") as f:
        genome_ids = [line.strip() for line in f if line.strip()]
        
    print(f"Total genomes to process: {len(genome_ids)}")
    
    results = []
    
    # Use max 50 threads to download faster from BV-BRC REST API
    max_workers = 50
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(download_genome, gid, out_dir): gid for gid in genome_ids}
        
        # We don't use tqdm here since it's running in background, just print progress periodically
        count = 0
        total = len(genome_ids)
        
        for future in as_completed(futures):
            res = future.result()
            results.append(res)
            count += 1
            if count % 500 == 0 or count == total:
                print(f"Progress: {count}/{total} ({(count/total)*100:.1f}%)")
                
    # Save report
    df = pd.DataFrame(results)
    df.to_csv("download_report_full.csv", index=False)
    
    success = df[df['download_status'].str.contains("Success")]
    failed = df[~df['download_status'].str.contains("Success")]
    
    print("\n--- Phase 2: Download Report ---")
    print(f"Download success rate: {len(success)} / {total} ({(len(success)/total)*100:.1f}%)")
    print(f"Missing/Suppressed genomes: {len(failed)}")

if __name__ == "__main__":
    main()

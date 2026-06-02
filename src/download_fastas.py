import os
import requests
import concurrent.futures
import pandas as pd
import time

def download_fasta(genome_id):
    output_dir = "data/raw/fasta_1000"
    output_path = os.path.join(output_dir, f"{genome_id}.fna")
    
    # Random backoff to avoid hammering the API at the exact same millisecond
    time.sleep(0.1)
    
    if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
        return {"genome_id": genome_id, "download_status": "Skipped (already exists)", "file_size": os.path.getsize(output_path)}
        
    url = f"https://www.bv-brc.org/api/genome_sequence/?eq(genome_id,{genome_id})&http_accept=application/dna+fasta"
    
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        
        with open(output_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                
        file_size = os.path.getsize(output_path)
        if file_size < 1024:
            os.remove(output_path)
            return {"genome_id": genome_id, "download_status": "Failed (Empty)", "file_size": 0}
            
        return {"genome_id": genome_id, "download_status": "Success", "file_size": file_size}
        
    except Exception as e:
        if os.path.exists(output_path):
            os.remove(output_path)
        return {"genome_id": genome_id, "download_status": f"Failed ({e})", "file_size": 0}

def main():
    print("Starting 1000 Genome bulk download...")
    output_dir = "data/raw/fasta_1000"
    os.makedirs(output_dir, exist_ok=True)
    
    with open("genome_ids_1000.txt", "r") as f:
        # Read unique IDs
        genome_ids = list(set([line.strip() for line in f if line.strip()]))
        
    print(f"Loaded {len(genome_ids)} unique genome IDs from file.")
    
    results = []
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        future_to_gid = {executor.submit(download_fasta, gid): gid for gid in genome_ids}
        
        for i, future in enumerate(concurrent.futures.as_completed(future_to_gid)):
            gid = future_to_gid[future]
            try:
                res = future.result()
                results.append(res)
                print(f"[{i+1}/{len(genome_ids)}] {gid} -> {res['download_status']}")
            except Exception as exc:
                print(f"[{i+1}/{len(genome_ids)}] Exception for {gid}: {exc}")
                results.append({"genome_id": gid, "download_status": f"Failed ({exc})", "file_size": 0})
                
    # Generate Report
    report_df = pd.DataFrame(results)
    report_df.to_csv("download_report.csv", index=False)
    
    success_count = len(report_df[report_df['download_status'].str.contains("Success|Skipped")])
    fail_count = len(report_df) - success_count
    
    print("\n--- Download Report ---")
    print(f"Total Requested: {len(genome_ids)}")
    print(f"Total Downloaded/Skipped: {success_count}")
    print(f"Total Missing/Failed: {fail_count}")
    print(f"Success Rate: {(success_count/len(genome_ids))*100:.1f}%")
    print(f"Report saved to 'download_report.csv'")

if __name__ == "__main__":
    main()

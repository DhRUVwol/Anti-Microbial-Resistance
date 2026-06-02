import os
import subprocess
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

def run_amrfinder_on_genome(fna_path, out_dir):
    genome_id = os.path.basename(fna_path).replace(".fna", "")
    out_file = os.path.join(out_dir, f"{genome_id}_amr.tsv")
    
    # Check if already processed successfully (file exists and >0 bytes)
    if os.path.exists(out_file) and os.path.getsize(out_file) > 0:
        return {"genome_id": genome_id, "status": "Success (Skipped)"}
        
    cmd = [
        "amrfinder",
        "-n", fna_path,
        "-O", "Escherichia",
        "--plus",
        "-o", out_file
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode == 0:
            if os.path.exists(out_file) and os.path.getsize(out_file) > 0:
                return {"genome_id": genome_id, "status": "Success"}
            else:
                return {"genome_id": genome_id, "status": "Failed (Empty Output)"}
        else:
            return {"genome_id": genome_id, "status": f"Failed (Exit Code {result.returncode})"}
    except subprocess.TimeoutExpired:
        return {"genome_id": genome_id, "status": "Failed (Timeout)"}
    except Exception as e:
        return {"genome_id": genome_id, "status": f"Failed ({str(e)})"}

def main():
    print("Starting Large-Scale AMRFinderPlus Processing...")
    
    in_dir = "data/fasta_full"
    out_dir = "data/amrfinder_outputs_full"
    os.makedirs(out_dir, exist_ok=True)
    
    # Check all fasta files available
    if not os.path.exists(in_dir):
        print(f"Error: {in_dir} does not exist.")
        return
        
    fna_files = [os.path.join(in_dir, f) for f in os.listdir(in_dir) if f.endswith(".fna")]
    total = len(fna_files)
    print(f"Found {total} FASTA files to process.")
    
    results = []
    
    # ProcessPoolExecutor for CPU-bound amrfinder tasks
    max_workers = os.cpu_count() or 4
    print(f"Using {max_workers} CPU cores...")
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(run_amrfinder_on_genome, fna, out_dir): fna for fna in fna_files}
        
        count = 0
        for future in as_completed(futures):
            res = future.result()
            results.append(res)
            count += 1
            if count % 100 == 0 or count == total:
                print(f"AMRFinder Progress: {count}/{total} ({(count/total)*100:.1f}%)")
                
    df = pd.DataFrame(results)
    df.to_csv("amrfinder_summary_full.csv", index=False)
    
    success = df[df['status'].str.contains("Success")]
    failed = df[~df['status'].str.contains("Success")]
    
    print("\n--- Phase 3: AMRFinderPlus Report ---")
    print(f"Processing success rate: {len(success)} / {total} ({(len(success)/total)*100:.1f}%)")
    print(f"Failed genomes: {len(failed)}")

if __name__ == "__main__":
    main()

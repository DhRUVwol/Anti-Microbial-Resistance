import os
import subprocess
import concurrent.futures
import pandas as pd

def run_amrfinder(fasta_file):
    fasta_dir = "./data/raw/fasta_1000"
    out_dir = "./data/processed/amrfinder_1000_output"
    
    genome_id = fasta_file.replace(".fna", "")
    input_path = os.path.join(fasta_dir, fasta_file)
    output_path = os.path.join(out_dir, f"{genome_id}_amr.tsv")
    
    # Skip if output already exists and is not empty
    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        return {"genome_id": genome_id, "status": "Skipped (already processed)"}
        
    cmd = [
        "amrfinder",
        "-n", input_path,
        "--organism", "Escherichia",
        "--name", genome_id
    ]
    
    try:
        with open(output_path, "w") as out_file:
            subprocess.run(cmd, stdout=out_file, stderr=subprocess.PIPE, check=True)
        return {"genome_id": genome_id, "status": "Success"}
    except subprocess.CalledProcessError as e:
        if os.path.exists(output_path):
            os.remove(output_path)
        return {"genome_id": genome_id, "status": f"Failed (Exit code {e.returncode})"}
    except Exception as e:
        return {"genome_id": genome_id, "status": f"Failed ({e})"}

def main():
    fasta_dir = "./data/raw/fasta_1000"
    out_dir = "./data/processed/amrfinder_1000_output"
    
    os.makedirs(out_dir, exist_ok=True)
    
    fasta_files = [f for f in os.listdir(fasta_dir) if f.endswith(".fna")]
    print(f"Found {len(fasta_files)} FASTA files to process.")
    
    max_workers = os.cpu_count() or 4
    print(f"Using {max_workers} concurrent workers for AMRFinderPlus.")
    
    results = []
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_fasta = {executor.submit(run_amrfinder, f): f for f in fasta_files}
        
        for i, future in enumerate(concurrent.futures.as_completed(future_to_fasta)):
            res = future.result()
            results.append(res)
            print(f"[{i+1}/{len(fasta_files)}] {res['genome_id']} -> {res['status']}")
                
    # Generate Summary
    report_df = pd.DataFrame(results)
    report_df.to_csv("amrfinder_summary.csv", index=False)
    
    success_count = len(report_df[report_df['status'].str.contains("Success|Skipped")])
    fail_count = len(report_df) - success_count
    
    print("\n--- AMRFinder Processing Summary ---")
    print(f"Total Successful/Skipped: {success_count}")
    print(f"Total Failed: {fail_count}")
    print(f"Report saved to 'amrfinder_summary.csv'")

if __name__ == "__main__":
    main()

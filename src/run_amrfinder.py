import os
import subprocess
import time

def main():
    fasta_dir = "./FASTA Specific Dataset"
    out_dir = "./data/processed/amrfinder_output"
    
    os.makedirs(out_dir, exist_ok=True)
    
    # Check if amrfinder is installed
    try:
        subprocess.run(["amrfinder", "--version"], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:
        print("Error: AMRFinderPlus is not installed or not in PATH.")
        return

    # Update database
    print("Updating AMRFinderPlus database...")
    subprocess.run(["amrfinder", "-u"], check=True)
    
    fasta_files = [f for f in os.listdir(fasta_dir) if f.endswith(".fasta")]
    print(f"Found {len(fasta_files)} FASTA files. Starting processing...")
    
    for i, fasta_file in enumerate(fasta_files):
        genome_id = fasta_file.replace("BVBRC_genome_sequence_", "").replace(".fasta", "")
        input_path = os.path.join(fasta_dir, fasta_file)
        output_path = os.path.join(out_dir, f"{genome_id}_amr.tsv")
        
        print(f"[{i+1}/{len(fasta_files)}] Processing {genome_id}...")
        
        cmd = [
            "amrfinder",
            "-n", input_path,
            "--organism", "Escherichia",
            "--name", genome_id
        ]
        
        with open(output_path, "w") as out_file:
            subprocess.run(cmd, stdout=out_file, stderr=subprocess.PIPE, check=True)
            
    print("All genomes processed successfully!")

if __name__ == "__main__":
    main()

mkdir -p fasta_downloads

while read gid
do
    echo "Downloading ${gid}.fna..."
    
    # BV-BRC's FTP is deprecated. We must use their REST API for genome downloads.
    wget -q -O fasta_downloads/${gid}.fna "https://www.bv-brc.org/api/genome_sequence/?eq(genome_id,${gid})&http_accept=application/dna+fasta"
    
    # Check if file was actually downloaded and is not empty
    if [ -s "fasta_downloads/${gid}.fna" ]; then
        echo "✅ Success: ${gid}.fna"
    else
        echo "❌ Failed: ${gid}.fna (File is empty or not found)"
        rm -f "fasta_downloads/${gid}.fna"
    fi
done < genome_ids_10.txt

echo "Download process finished."

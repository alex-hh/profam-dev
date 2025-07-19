#!/bin/bash

# Check if correct number of arguments is provided
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <target_directory> <desired_number_of_files>"
    exit 1
fi

target_dir="$1"
desired_num="$2"

# Check if target directory exists
if [ ! -d "$target_dir" ]; then
    echo "Error: Directory $target_dir does not exist"
    exit 1
fi

# Find all mapping files
mapping_files=($(find "$target_dir" -name "*mapping"))
total_files=${#mapping_files[@]}

# Check if we have enough files
if [ "$total_files" -lt "$desired_num" ]; then
    echo "Error: Found only $total_files mapping files, but $desired_num were requested"
    exit 1
fi

# If desired number equals total files, nothing to do
if [ "$total_files" -eq "$desired_num" ]; then
    echo "Already have exactly $desired_num mapping files"
    exit 0
fi

# Calculate how many files to merge at a time
files_per_merge=$(( (total_files + desired_num - 1) / desired_num ))

# Create temporary directory for merged files
temp_dir=$(mktemp -d)
merged_count=0
output_count=0

# Merge files in groups
for ((i=0; i<total_files; i+=files_per_merge)); do
    # Calculate end index for current group
    end=$((i + files_per_merge - 1))
    if [ $end -ge $total_files ]; then
        end=$((total_files - 1))
    fi
    
    # Create output filename
    output_file="$temp_dir/merged_${output_count}.mapping"
    
    # Merge current group of files
    if [ $i -eq $end ]; then
        cp "${mapping_files[$i]}" "$output_file"
    else
        # First file
        cat "${mapping_files[$i]}" > "$output_file"
        # Remaining files in the group
        for j in $(seq $((i + 1)) $end); do
            cat "${mapping_files[$j]}" >> "$output_file"
        done
    fi
    
    output_count=$((output_count + 1))
done

# Move merged files back to target directory
for file in "$temp_dir"/*.mapping; do
    mv "$file" "$target_dir/"
done

# Cleanup
rm -rf "$temp_dir"

echo "Successfully merged files. New number of mapping files: $output_count"
import re
import pandas as pd


def extract_test_acc_to_excel(log_file_path, output_excel_path):
    """
    Extracts 'epoch' and 'TEST ACC' from a log file and saves it to an Excel file.

    Args:
    - log_file_path: Path to the log file.
    - output_excel_path: Path to save the Excel file.
    """
    # Read the log file
    with open(log_file_path, "r") as file:
        log_content = file.readlines()

    # Extract data using regex
    data = []
    for line in log_content:
        epoch_match = re.search(r"epoch: (\d+)", line)
        acc_match = re.search(r"TEST ACC: \[(\d+\.\d+)", line)
        if epoch_match and acc_match:
            epoch = int(epoch_match.group(1))
            accuracy = float(acc_match.group(1))
            data.append({"Epoch": epoch, "ACC": accuracy})

    # Convert extracted data to a DataFrame
    df = pd.DataFrame(data)

    # Save to Excel
    df.to_excel(output_excel_path, index=False)
    print(f"Data extracted and saved to {output_excel_path}")


# Example usage
log_file_path = "../checkpoints/airfoil-simple-11test-2e5/testacc_log.txt"  # Replace with your log file path
output_excel_path = "../checkpoints/airfoil-simple-11test-2e5.xlsx"  # Replace with desired output file path
extract_test_acc_to_excel(log_file_path, output_excel_path)

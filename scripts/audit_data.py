import json

from rxrx3dti.data import list_dataset_files, write_audit


if __name__ == "__main__":
    files = list_dataset_files()
    print("Hugging Face repository files:")
    print("\n".join(files))
    audit = write_audit()
    print(json.dumps(audit, indent=2, default=str))

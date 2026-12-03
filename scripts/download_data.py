from rxrx3dti.data import download_inputs, download_relationship_annotations


if __name__ == "__main__":
    downloaded = {**download_inputs(), **download_relationship_annotations()}
    for name, path in downloaded.items():
        print(f"{name}: {path}")

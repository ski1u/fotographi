import typer
from .images import findImages
from .embed import embedImages

from PIL import Image

app = typer.Typer(help="a tool for filmmakers.") # --help

# app.command("findimgs")(findImages)
@app.command("findimgs")
def printDetails(path: str): # Higher-order function, uses findImages that returns a list and uses it to print after running CLI
    images = findImages(path)
    for image in images:
        with Image.open(image) as img:
                print(f"""
                    {image.name}
                    Details: {(img.size, img.mode)}
                """)

@app.command("embedimgs")
def printEmbeds(path: str, label: str):
    embeddings = embedImages(path, label)

    for image, score in embeddings:
        print(image, score)

# Added this because "foto" would also run the function above ^, instead of providing the command name
@app.callback() # Dummy command so Typer doesn't think the CLI just runs one function
def dummy():
    pass

if __name__ == "__main__":
    app()
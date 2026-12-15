import typer
from .images import findImages

from PIL import Image

app = typer.Typer(help="a tool for filmmakers.") # --help

# app.command("findimgs")(findImages) w/o higher-order function
@app.command("findimgs")
def printDetails(): # Higher-order function, uses findImages that returns a list and uses it to print after running CLI
    """Finds all image files and returns out their detail of a given folder path."""
    images = findImages()
    for image in images:
        with Image.open(image) as img:
                print(f"""
                    {image.name}
                    Details: {(img.size, img.mode)}
                """)

@app.command("embedimgs")
def printEmbeds(label: str):
    """Fetches images of a folder path, embeds it, and returns it's embedding value"""
    from .embed import embedImages
    embeddings = embedImages(label)

    for image, score in embeddings:
        print(image.name, score)

@app.callback() # Dummy command so Typer doesn't think the CLI just runs one function
def dummy():
    pass

if __name__ == "__main__":
    app()
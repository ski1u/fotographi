import typer

app = typer.Typer(help="a tool for filmmakers.") # --help

# app.command("findimgs")(find_images) w/o higher-order function
@app.command("find-images")
def print_details(): # Higher-order function, uses find_images that returns a list and uses it to print after running CLI
    """Finds all image files and returns out their detail of a given folder path."""
    from PIL import Image
    from .helpers.images import find_images

    images = find_images()
    for image in images:
        with Image.open(image) as img:
                print(f"""
                    {image.name}
                    Details: {(img.size, img.mode)}
                """)

@app.command("embed-images")
def print_embeds(label: str):
    """Fetches images of a folder path, embeds it, and returns it's embedding value"""
    from .helpers.embed import embed_images

    embeddings = embed_images(label)

    for image, score in embeddings:
        print(image.name, score)

@app.command("index")
def print_index(path: str = typer.Argument("")):
    """Fetches images of a folder path, embeds it into vectors, and saves it for the search CLI until indexed to another folder"""
    from .index import index
    
    index(path)

@app.command("search")
def print_search(query: str):
    """Searches the best images based off of indexed images by ranking similarity scores"""
    from .search import search

    contents = search(query)
    # print(contents)

@app.callback() # Dummy command so Typer doesn't think the CLI just runs one function
def dummy():
    pass

if __name__ == "__main__":
    app()
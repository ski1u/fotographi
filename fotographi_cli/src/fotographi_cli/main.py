import typer

app = typer.Typer(help="a tool for photographers, filmmakers, and video editors.") # --help

# app.command("findimgs")(image-details) w/o higher-order function
@app.command("image-details")
def print_details(path: str = typer.Argument("")): # higher-order function, uses find_images that returns a list and uses it to print after running CLI
    """Finds all image files and returns out their detail of a given folder path."""
    from PIL import Image

    from .helpers.images import find_images

    images = find_images(path, indiv=True)
    for image in images:
        with Image.open(image) as img:
                print(f"""
                    {image.name}
                    Details: {(img.size, img.mode)}
                """)

@app.command("index")
def print_index(path: str = typer.Argument("")):
    """Fetches images of a folder path, embeds it into vectors, and saves it for the search CLI until indexed to another folder"""
    from .index import index
    
    index(path)

@app.command("search")
def print_search(query: str):
    """Searches the best images based off of indexed images by ranking similarity scores"""
    from .search import search

    try: contents = search(query)
    except FileNotFoundError: print("Folder not indexed yet.")
    else: print(contents)

@app.callback() # dummy command so Typer doesn't think the CLI just runs one function
def dummy():
    pass

if __name__ == "__main__":
    app()
import typer
from .images import findImages

app = typer.Typer(help="a tool for filmmakers.") # --help

# app.command("findimgs")(findImages)
@app.command("findimgs")
def printImages(path: str): # Higher-order function, uses findImages that returns a list and uses it to print after running CLI
    images = findImages(path)
    for img in images:
        name = img.get("name")
        details = img.get("details")
        print(f"""
            {name}
            Details: {details}
        """)

# Added this because "foto" would also run the function above ^, instead of providing the command name
@app.callback() # Dummy command so Typer doesn't think the CLI just runs one function
def dummy():
    pass

if __name__ == "__main__":
    app()
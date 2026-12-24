"""Expose V3's own projection and a pre-light compositing hook in the isolated copy."""


def instrument_materials(source: str) -> str:
    start = source.index("        shadows=np.zeros")
    end = source.index("        replacement = (replacement.astype", start)
    project = source[start:end]
    # Retain the same shadow pass, frustum tests, polygons, painter order and AA.
    project = project.replace("for item in self.solids:", "for j,item in enumerate(self.solids):")
    project = project.replace("item.polygons[i][1]))", "item.polygons[i][1],j))")
    if "enumerate(self.solids)" not in project or "item.polygons[i][1],j" not in project:
        raise ValueError("Unexpected solid projection")
    silhouettes = "        silhouettes=np.zeros((H,W),np.uint8)\n"
    project = project.replace(silhouettes, "")
    source = (source[:start] + silhouettes +
              "        shadow,visible = self.project_solids(K,extr) if d1 is None else d1.projection\n" +
              source[end:])
    edits = [
        ("    def render(self, rgb, labels, K, extr):",
         "    def project_solids(self, K, extr):\n" + project + "        return shadow,visible\n\n"
         "    def render(self, rgb, labels, K, extr, d1=None):"),
        ("        for _,pixels,color in sorted(visible,key=lambda t:t[0],reverse=True):",
         "        for _,pixels,color,j in sorted(visible,key=lambda t:t[0],reverse=True):\n"
         "            if d1 is not None and j in d1.hide: continue"),
        ("        image=rgb.copy()", "        if d1 is not None: d1.paint(replacement)\n        image=rgb.copy()"),
    ]
    for before, after in edits:
        if source.count(before) != 1:
            raise ValueError("Unsupported V3 renderer: " + before)
        source = source.replace(before, after)
    compile(source, "materials.py", "exec")
    return source

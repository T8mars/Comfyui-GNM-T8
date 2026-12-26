"""Expose one set of declarations through both ComfyUI APIs."""


def as_v3(node, io):
    types = {
        "FLOAT": io.Float, "INT": io.Int, "STRING": io.String,
        "BOOLEAN": io.Boolean, "IMAGE": io.Image, "MASK": io.Mask,
        "MESH": getattr(io, "Mesh", None), "VIDEO": getattr(io, "Video", None),
    }

    def port(kind):
        return types.get(kind) or io.Custom(kind)

    class NativeNode(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            items = []
            for group, fields in node.INPUT_TYPES().items():
                for name, (kind, *args) in fields.items():
                    options = dict(args[0]) if args else {}
                    options["optional"] = group == "optional"
                    if isinstance(kind, list):
                        items.append(io.Combo.Input(name, options=kind, **options))
                    else:
                        items.append(port(kind).Input(name, **options))
            return io.Schema(
                node_id=node.__name__, display_name=node.TITLE, category=node.CATEGORY,
                description=node.DESCRIPTION, inputs=items, is_output_node=node.OUTPUT_NODE,
                outputs=[port(t).Output(display_name=n)
                         for t, n in zip(node.RETURN_TYPES, node.RETURN_NAMES)],
            )

        @classmethod
        def execute(cls, **kwargs):
            return io.NodeOutput(*node.run(**kwargs))

        if hasattr(node, "IS_CHANGED"):
            @classmethod
            def fingerprint_inputs(cls, **kwargs):
                return node.IS_CHANGED(**kwargs)

    NativeNode.__name__ = NativeNode.__qualname__ = node.__name__
    return NativeNode

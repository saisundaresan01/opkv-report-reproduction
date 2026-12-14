"""Build a rectangular masked page table from per-request physical page IDs."""


def pad_page_rows(rows, block_size):
    width = max((len(table) for table, _ in rows), default=0)
    tables, masks = [], []
    for table, mask in rows:
        if len(mask) != len(table) * block_size:
            raise ValueError("each page requires a full slot mask")
        padding = width - len(table)
        tables.append(list(table) + [0] * padding)
        masks.append(list(mask) + [False] * (padding * block_size))
    return tables, masks

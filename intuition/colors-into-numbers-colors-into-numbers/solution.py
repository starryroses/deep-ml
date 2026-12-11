def encode(color, all_colors):
    index = all_colors.index(color)
    encodings = [0 for i in range(len(all_colors))]
    encodings[index] = 1
    return encodings
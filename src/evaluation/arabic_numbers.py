import re

NUMBERS = {
    0: "صفر", 1: "واحد واحدة", 2: "اثنان اثنين اتنين تنين ثنين", 3: "ثلاث ثلاثة تلات تلاتة",
    4: "اربع اربعة", 5: "خمس خمسة", 6: "ست ستة", 7: "سبع سبعة", 8: "ثمان ثماني ثمانية تمان تمانة تمنة",
    9: "تسع تسعة", 10: "عشر عشرة", 11: "احدعش حدعش", 12: "اتنعش اطنعش", 13: "تلتعش تلاتعش", 14: "اربعتعش",
    15: "خمستعش", 16: "ستعش", 17: "سبعتعش", 18: "تمنتعش", 19: "تسعتعش", 20: "عشرون عشرين",
    30: "ثلاثون ثلاثين تلاتين", 40: "اربعون اربعين", 50: "خمسون خمسين", 60: "ستون ستين",
    70: "سبعون سبعين", 80: "ثمانون ثمانين تمانين", 90: "تسعون تسعين", 100: "مئة مائة مية",
    200: "مئتان مئتين مائتين ميتين", 300: "ثلاثمئة ثلاثمائة ثلاثمية تلتمية", 400: "اربعمئة اربعمائة اربعمية",
    500: "خمسمئة خمسمائة خمسمية", 600: "ستمئة ستمائة ستمية", 700: "سبعمئة سبعمائة سبعمية",
    800: "ثمانمئة ثمانمائة تمنمية", 900: "تسعمئة تسعمائة تسعمية", 1000: "الف الاف", 2000: "الفان الفين",
}
VALUES = {word: value for value, words in NUMBERS.items() for word in words.split()}


def read_number(word: str) -> int | None:
    return int(word) if word.isdecimal() else VALUES.get(word)


def combine(number: int, value: int, joined: bool) -> int | None:
    if not joined:
        if value == 1000 and number < 1000:
            return number * 1000
        if value == 10 and 0 < number < 10:
            return number + 10
        return None
    if 20 <= value < 100 and value % 10 == 0 and 0 < number % 100 < 10:
        return number + value
    if value < 100 and number >= 100 and number % 100 == 0:
        return number + value
    if 100 <= value < 1000 and number >= 1000 and number % 1000 == 0:
        return number + value
    return None


def numbers_to_digits(text: str) -> str:
    text = re.sub(r"(?<=\d)[,٬](?=\d{3})", "", text)
    result, number = [], None
    for word in text.split():
        prefix = ""
        value = read_number(word)
        if value is None and word[0] in "وب" and read_number(word[1:]) is not None:
            prefix, value = word[0], read_number(word[1:])

        together = None
        if number is not None and value is not None and prefix != "ب":
            together = combine(number, value, joined=prefix == "و")
        if together is not None:
            number = together
            continue

        if number is not None:
            result.append(str(number))
        if prefix:
            result.append(prefix)
        number = value
        if value is None:
            result.append(word)
    if number is not None:
        result.append(str(number))
    return " ".join(result)

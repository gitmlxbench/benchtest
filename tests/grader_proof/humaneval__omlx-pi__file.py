from typing import List, Optional, Tuple, Any
import math
import hashlib


def has_close_elements(numbers: List[float], threshold: float) -> bool:
    for i in range(len(numbers)):
        for j in range(i + 1, len(numbers)):
            if abs(numbers[i] - numbers[j]) < threshold:
                return True
    return False


def separate_paren_groups(paren_string: str) -> List[str]:
    result = []
    current = []
    depth = 0
    for ch in paren_string:
        if ch == '(':
            depth += 1
            current.append(ch)
        elif ch == ')':
            depth -= 1
            current.append(ch)
            if depth == 0:
                result.append(''.join(current))
                current = []
    return result


def truncate_number(number: float) -> float:
    return number - int(number)


def below_zero(operations: List[int]) -> bool:
    balance = 0
    for op in operations:
        balance += op
        if balance < 0:
            return True
    return False


def mean_absolute_deviation(numbers: List[float]) -> float:
    mean = sum(numbers) / len(numbers)
    return sum(abs(x - mean) for x in numbers) / len(numbers)


def intersperse(numbers: List[int], delimeter: int) -> List[int]:
    if not numbers:
        return []
    result = []
    for i, num in enumerate(numbers):
        if i > 0:
            result.append(delimeter)
        result.append(num)
    return result


def parse_nested_parens(paren_string: str) -> List[int]:
    result = []
    for group in paren_string.split():
        depth = 0
        max_depth = 0
        for ch in group:
            if ch == '(':
                depth += 1
                max_depth = max(max_depth, depth)
            elif ch == ')':
                depth -= 1
        result.append(max_depth)
    return result


def filter_by_substring(strings: List[str], substring: str) -> List[str]:
    return [s for s in strings if substring in s]


def sum_product(numbers: List[int]) -> Tuple[int, int]:
    s = 0
    p = 1
    for n in numbers:
        s += n
        p *= n
    return (s, p)


def rolling_max(numbers: List[int]) -> List[int]:
    result = []
    current_max = float('-inf')
    for n in numbers:
        current_max = max(current_max, n)
        result.append(current_max)
    return result


def is_palindrome(string: str) -> bool:
    return string == string[::-1]


def make_palindrome(string: str) -> str:
    if not string:
        return ''
    for i in range(len(string)):
        if is_palindrome(string[i:]):
            return string + string[:i][::-1]
    return string + string[::-1]


def string_xor(a: str, b: str) -> str:
    return ''.join('1' if x != y else '0' for x, y in zip(a, b))


def longest(strings: List[str]) -> Optional[str]:
    if not strings:
        return None
    return max(strings, key=len)


def greatest_common_divisor(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def all_prefixes(string: str) -> List[str]:
    return [string[:i] for i in range(1, len(string) + 1)]


def string_sequence(n: int) -> str:
    return ' '.join(str(i) for i in range(n + 1))


def count_distinct_characters(string: str) -> int:
    return len(set(string.lower()))


def parse_music(music_string: str) -> List[int]:
    note_map = {'o': 4, 'o|': 2, '.|': 1}
    return [note_map[n] for n in music_string.split()]


def how_many_times(string: str, substring: str) -> int:
    count = 0
    start = 0
    while True:
        pos = string.find(substring, start)
        if pos == -1:
            break
        count += 1
        start = pos + 1
    return count


def sort_numbers(numbers: str) -> str:
    value_map = {
        'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4,
        'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9
    }
    reverse_map = {v: k for k, v in value_map.items()}
    if not numbers.strip():
        return ''
    nums = [value_map[n] for n in numbers.split()]
    nums.sort()
    return ' '.join(reverse_map[n] for n in nums)


def find_closest_elements(numbers: List[float]) -> Tuple[float, float]:
    sorted_nums = sorted(numbers)
    min_diff = float('inf')
    result = (sorted_nums[0], sorted_nums[1])
    for i in range(len(sorted_nums) - 1):
        diff = sorted_nums[i + 1] - sorted_nums[i]
        if diff < min_diff:
            min_diff = diff
            result = (sorted_nums[i], sorted_nums[i + 1])
    return result


def rescale_to_unit(numbers: List[float]) -> List[float]:
    min_val = min(numbers)
    max_val = max(numbers)
    range_val = max_val - min_val
    return [(x - min_val) / range_val for x in numbers]


def filter_integers(values: List[Any]) -> List[int]:
    return [v for v in values if isinstance(v, int)]


def strlen(string: str) -> int:
    return len(string)


def largest_divisor(n: int) -> int:
    for i in range(n - 1, 0, -1):
        if n % i == 0:
            return i
    return 1


def factorize(n: int) -> List[int]:
    factors = []
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors.append(d)
            n //= d
        d += 1
    if n > 1:
        factors.append(n)
    return factors


def remove_duplicates(numbers: List[int]) -> List[int]:
    from collections import Counter
    counts = Counter(numbers)
    return [n for n in numbers if counts[n] == 1]


def flip_case(string: str) -> str:
    return string.swapcase()


def concatenate(strings: List[str]) -> str:
    return ''.join(strings)


def filter_by_prefix(strings: List[str], prefix: str) -> List[str]:
    return [s for s in strings if s.startswith(prefix)]


def get_positive(l: list):
    return [x for x in l if x > 0]


def is_prime(n):
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    for i in range(3, int(n**0.5) + 1, 2):
        if n % i == 0:
            return False
    return True


def poly(xs: list, x: float):
    return sum([coeff * math.pow(x, i) for i, coeff in enumerate(xs)])


def find_zero(xs: list):
    begin, end = -1.0, 1.0
    while poly(xs, begin) * poly(xs, end) > 0:
        begin *= 2.0
        end *= 2.0
    while end - begin > 1e-10:
        center = (begin + end) / 2.0
        if poly(xs, center) * poly(xs, begin) > 0:
            begin = center
        else:
            end = center
    return begin


def sort_third(l: list):
    l = list(l)
    third = sorted(l[i] for i in range(0, len(l), 3))
    idx = 0
    for i in range(0, len(l), 3):
        l[i] = third[idx]
        idx += 1
    return l


def unique(l: list):
    return sorted(set(l))


def max_element(l: list):
    return max(l)


def fizz_buzz(n: int):
    count = 0
    for i in range(n):
        if i % 11 == 0 or i % 13 == 0:
            count += str(i).count('7')
    return count


def sort_even(l: list):
    evens = sorted(l[i] for i in range(0, len(l), 2))
    l = list(l)
    for idx, i in enumerate(range(0, len(l), 2)):
        l[i] = evens[idx]
    return l


def encode_cyclic(s: str):
    groups = [s[(3 * i):min((3 * i + 3), len(s))] for i in range((len(s) + 2) // 3)]
    groups = [(group[1:] + group[0]) if len(group) == 3 else group for group in groups]
    return "".join(groups)


def decode_cyclic(s: str):
    return encode_cyclic(encode_cyclic(s))


def prime_fib(n: int):
    def is_prime(num):
        if num < 2:
            return False
        if num == 2:
            return True
        if num % 2 == 0:
            return False
        for i in range(3, int(num**0.5) + 1, 2):
            if num % i == 0:
                return False
        return True

    count = 0
    a, b = 0, 1
    while True:
        a, b = b, a + b
        if is_prime(a):
            count += 1
            if count == n:
                return a


def triples_sum_to_zero(l: list):
    for i in range(len(l)):
        for j in range(i + 1, len(l)):
            for k in range(j + 1, len(l)):
                if l[i] + l[j] + l[k] == 0:
                    return True
    return False


def car_race_collision(n: int):
    return n * n


def incr_list(l: list):
    return [x + 1 for x in l]


def pairs_sum_to_zero(l):
    for i in range(len(l)):
        for j in range(i + 1, len(l)):
            if l[i] + l[j] == 0:
                return True
    return False


def change_base(x: int, base: int):
    if x == 0:
        return '0'
    digits = []
    while x > 0:
        digits.append(str(x % base))
        x //= base
    return ''.join(reversed(digits))


def triangle_area(a, h):
    return 0.5 * a * h


def fib4(n: int):
    if n == 0:
        return 0
    if n == 1:
        return 0
    if n == 2:
        return 2
    if n == 3:
        return 0
    a, b, c, d = 0, 0, 2, 0
    for _ in range(4, n + 1):
        a, b, c, d = b, c, d, a + b + c + d
    return d


def median(l: list):
    s = sorted(l)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def is_palindrome(text: str):
    return text == text[::-1]


def modp(n: int, p: int):
    return pow(2, n, p)


def encode_shift(s: str):
    return "".join([chr(((ord(ch) + 5 - ord("a")) % 26) + ord("a")) for ch in s])


def decode_shift(s: str):
    return "".join([chr(((ord(ch) - 5 - ord("a")) % 26) + ord("a")) for ch in s])


def remove_vowels(text):
    vowels = 'aeiouAEIOU'
    return ''.join(c for c in text if c not in vowels)


def below_threshold(l: list, t: int):
    return all(x < t for x in l)


def add(x: int, y: int):
    return x + y


def same_chars(s0: str, s1: str):
    return set(s0) == set(s1)


def fib(n: int):
    if n <= 0:
        return 0
    a, b = 0, 1
    for _ in range(n - 1):
        a, b = b, a + b
    return b


def correct_bracketing(brackets: str):
    depth = 0
    for ch in brackets:
        if ch == '<':
            depth += 1
        elif ch == '>':
            depth -= 1
        if depth < 0:
            return False
    return depth == 0


def monotonic(l: list):
    inc = all(l[i] <= l[i + 1] for i in range(len(l) - 1))
    dec = all(l[i] >= l[i + 1] for i in range(len(l) - 1))
    return inc or dec


def common(l1: list, l2: list):
    return sorted(set(l1) & set(l2))


def largest_prime_factor(n: int):
    largest = 1
    d = 2
    while d * d <= n:
        while n % d == 0:
            largest = d
            n //= d
        d += 1
    if n > 1:
        largest = n
    return largest


def sum_to_n(n: int):
    return n * (n + 1) // 2


def correct_bracketing(brackets: str):
    depth = 0
    for ch in brackets:
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
        if depth < 0:
            return False
    return depth == 0


def derivative(xs: list):
    return [i * xs[i] for i in range(1, len(xs))]


def fibfib(n: int):
    if n <= 0:
        return 0
    if n <= 2:
        return 1 if n == 2 else 0
    a, b, c = 0, 0, 1
    for _ in range(3, n + 1):
        a, b, c = b, c, a + b + c
    return c


def vowels_count(s):
    count = 0
    vowels = 'aeiouAEIOU'
    for i, ch in enumerate(s):
        if ch in vowels:
            count += 1
        elif ch in 'yY' and i == len(s) - 1:
            count += 1
    return count


def circular_shift(x, shift):
    s = str(x)
    if shift > len(s):
        return s[::-1]
    shift = shift % len(s)
    return s[-shift:] + s[:-shift]


def digitSum(s):
    return sum(ord(c) for c in s if c.isupper())


def fruit_distribution(s, n):
    parts = s.split()
    apples = int(parts[0])
    oranges = int(parts[3])
    return n - apples - oranges


def pluck(arr):
    if not arr:
        return []
    min_val = float('inf')
    min_idx = -1
    for i, v in enumerate(arr):
        if v % 2 == 0 and v < min_val:
            min_val = v
            min_idx = i
    if min_idx == -1:
        return []
    return [min_val, min_idx]


def search(lst):
    from collections import Counter
    counts = Counter(lst)
    result = -1
    for num, freq in counts.items():
        if num > 0 and freq >= num:
            result = max(result, num)
    return result


def strange_sort_list(lst):
    if not lst:
        return []
    lst = sorted(lst)
    result = []
    left, right = 0, len(lst) - 1
    while left <= right:
        result.append(lst[left])
        left += 1
        if left <= right:
            result.append(lst[right])
            right -= 1
    return result


def triangle_area(a, b, c):
    import math
    if a + b <= c or a + c <= b or b + c <= a:
        return -1
    s = (a + b + c) / 2
    area = math.sqrt(s * (s - a) * (s - b) * (s - c))
    return round(area, 2)


def will_it_fly(q, w):
    return q == q[::-1] and sum(q) <= w


def smallest_change(arr):
    count = 0
    n = len(arr)
    for i in range(n // 2):
        if arr[i] != arr[n - 1 - i]:
            count += 1
    return count


def total_match(lst1, lst2):
    len1 = sum(len(s) for s in lst1)
    len2 = sum(len(s) for s in lst2)
    if len1 <= len2:
        return lst1
    return lst2


def is_multiply_prime(a):
    def is_prime(n):
        if n < 2:
            return False
        for i in range(2, int(n**0.5) + 1):
            if n % i == 0:
                return False
        return True
    factors = []
    d = 2
    temp = a
    while d * d <= temp:
        while temp % d == 0:
            factors.append(d)
            temp //= d
        d += 1
    if temp > 1:
        factors.append(temp)
    return len(factors) == 3


def is_simple_power(x, n):
    if n == 1:
        return x == 1
    power = 1
    while power < x:
        power *= n
    return power == x


def iscube(a):
    if a < 0:
        a = -a
    r = round(a ** (1/3))
    for candidate in [r - 1, r, r + 1]:
        if candidate ** 3 == a:
            return True
    return False


def hex_key(num):
    prime_digits = set('2357BD')
    return sum(1 for ch in num if ch in prime_digits)


def decimal_to_binary(decimal):
    return 'db' + bin(decimal)[2:] + 'db'


def is_happy(s):
    if len(s) < 3:
        return False
    for i in range(len(s) - 2):
        if s[i] == s[i+1] or s[i] == s[i+2] or s[i+1] == s[i+2]:
            return False
    return True


def numerical_letter_grade(grades):
    result = []
    for gpa in grades:
        if gpa == 4.0:
            result.append('A+')
        elif gpa > 3.7:
            result.append('A')
        elif gpa > 3.3:
            result.append('A-')
        elif gpa > 3.0:
            result.append('B+')
        elif gpa > 2.7:
            result.append('B')
        elif gpa > 2.3:
            result.append('B-')
        elif gpa > 2.0:
            result.append('C+')
        elif gpa > 1.7:
            result.append('C')
        elif gpa > 1.3:
            result.append('C-')
        elif gpa > 1.0:
            result.append('D+')
        elif gpa > 0.7:
            result.append('D')
        elif gpa > 0.0:
            result.append('D-')
        else:
            result.append('E')
    return result


def prime_length(string):
    n = len(string)
    if n < 2:
        return False
    for i in range(2, int(n**0.5) + 1):
        if n % i == 0:
            return False
    return True


def starts_one_ends(n):
    if n == 1:
        return 1
    # n-digit numbers: 10^(n-1) to 10^n - 1
    # start with 1: 10^(n-1)
    # end with 1: 9 * 10^(n-2)
    # start and end with 1: 10^(n-2)
    return 10**(n-1) + 9 * 10**(n-2) - 10**(n-2)


def solve(N):
    digit_sum = sum(int(d) for d in str(N))
    return bin(digit_sum)[2:]


def add(lst):
    return sum(lst[i] for i in range(1, len(lst), 2) if lst[i] % 2 == 0)


def anti_shuffle(s):
    words = s.split(' ')
    return ' '.join(''.join(sorted(w)) for w in words)


def get_row(lst, x):
    result = []
    for i, row in enumerate(lst):
        cols = [j for j, v in enumerate(row) if v == x]
        cols.sort(reverse=True)
        for j in cols:
            result.append((i, j))
    return result


def sort_array(array):
    if not array:
        return []
    if (array[0] + array[-1]) % 2 == 0:
        return sorted(array, reverse=True)
    return sorted(array)


def encrypt(s):
    result = []
    for ch in s:
        if ch.isalpha():
            shift = 2 * 2
            result.append(chr((ord(ch) - ord('a') + shift) % 26 + ord('a')))
        else:
            result.append(ch)
    return ''.join(result)


def next_smallest(lst):
    unique = sorted(set(lst))
    if len(unique) < 2:
        return None
    return unique[1]


def is_bored(S):
    import re
    sentences = re.split(r'[.?!]', S)
    count = 0
    for s in sentences:
        words = s.strip().split()
        if words and words[0] == 'I':
            count += 1
    return count


def any_int(x, y, z):
    if not (isinstance(x, int) and isinstance(y, int) and isinstance(z, int)):
        return False
    return x + y == z or x + z == y or y + z == x


def encode(message):
    vowels = 'aeiouAEIOU'
    message = message.swapcase()
    return ''.join([chr(ord(ch) + 2) if ch in vowels else ch for ch in message])


def skjkasdkd(lst):
    def is_prime(n):
        if n < 2:
            return False
        for i in range(2, int(n**0.5) + 1):
            if n % i == 0:
                return False
        return True
    max_prime = max(x for x in lst if is_prime(x))
    return sum(int(d) for d in str(max_prime))


def check_dict_case(dict):
    if not dict:
        return False
    keys = list(dict.keys())
    if not all(isinstance(k, str) for k in keys):
        return False
    all_lower = all(k.islower() for k in keys)
    all_upper = all(k.isupper() for k in keys)
    return all_lower or all_upper


def count_up_to(n):
    def is_prime(num):
        if num < 2:
            return False
        for i in range(2, int(num**0.5) + 1):
            if num % i == 0:
                return False
        return True
    return [i for i in range(2, n) if is_prime(i)]


def multiply(a, b):
    return abs(a) % 10 * (abs(b) % 10)


def count_upper(s):
    vowels = 'AEIOU'
    return sum(1 for i in range(0, len(s), 2) if s[i] in vowels)


def closest_integer(value):
    from decimal import Decimal, ROUND_HALF_UP
    d = Decimal(value)
    return int(d.to_integral_value(rounding=ROUND_HALF_UP))


def make_a_pile(n):
    return [n + 2 * i for i in range(n)]


def words_string(s):
    if not s:
        return []
    s = s.replace(',', ' ')
    return s.split()


def choose_num(x, y):
    if x > y:
        return -1
    if y % 2 == 0:
        return y
    if y - 1 >= x:
        return y - 1
    return -1


def rounded_avg(n, m):
    if n > m:
        return -1
    total = sum(range(n, m + 1))
    count = m - n + 1
    avg = total / count
    return bin(round(avg))


def unique_digits(x):
    result = []
    for num in x:
        if all(int(d) % 2 != 0 for d in str(num)):
            result.append(num)
    return sorted(result)


def by_length(arr):
    names = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five",
             6: "Six", 7: "Seven", 8: "Eight", 9: "Nine"}
    filtered = sorted([x for x in arr if 1 <= x <= 9], reverse=True)
    return [names[x] for x in filtered]


def f(n):
    result = []
    for i in range(1, n + 1):
        if i % 2 == 0:
            fact = 1
            for j in range(1, i + 1):
                fact *= j
            result.append(fact)
        else:
            result.append(i * (i + 1) // 2)
    return result


def even_odd_palindrome(n):
    def is_palindrome(num):
        s = str(num)
        return s == s[::-1]
    even_count = 0
    odd_count = 0
    for i in range(1, n + 1):
        if is_palindrome(i):
            if i % 2 == 0:
                even_count += 1
            else:
                odd_count += 1
    return (even_count, odd_count)


def count_nums(arr):
    def digit_sum(n):
        if n < 0:
            return -int(str(n)[1][0]) + sum(int(d) for d in str(n)[2:])
        return sum(int(d) for d in str(n))
    return sum(1 for x in arr if digit_sum(x) > 0)


def move_one_ball(arr):
    if not arr:
        return True
    n = len(arr)
    count = 0
    for i in range(n):
        if arr[i] > arr[(i + 1) % n]:
            count += 1
    return count <= 1


def exchange(lst1, lst2):
    odd_count = sum(1 for x in lst1 if x % 2 != 0)
    even_count = sum(1 for x in lst2 if x % 2 == 0)
    return "YES" if even_count >= odd_count else "NO"


def histogram(test):
    from collections import Counter
    if not test:
        return {}
    words = test.split()
    counts = Counter(words)
    max_count = max(counts.values())
    return {k: v for k, v in counts.items() if v == max_count}


def reverse_delete(s, c):
    result = ''.join(ch for ch in s if ch not in c)
    return (result, result == result[::-1])


def odd_count(lst):
    result = []
    for s in lst:
        count = sum(1 for ch in s if int(ch) % 2 != 0)
        template = "the number of odd elements {}n the str{}ng {} of the {}nput."
        result.append(template.format(count, count, count, count))
    return result


def minSubArraySum(nums):
    min_sum = float('inf')
    current_sum = 0
    for num in nums:
        current_sum = min(num, current_sum + num)
        min_sum = min(min_sum, current_sum)
    return min_sum


def max_fill(grid, capacity):
    import math
    return sum(math.ceil(sum(row) / capacity) for row in grid)


def sort_array(arr):
    return sorted(arr, key=lambda x: (bin(x).count('1'), x))


def select_words(s, n):
    vowels = set('aeiouAEIOU')
    result = []
    for word in s.split():
        consonant_count = sum(1 for ch in word if ch.isalpha() and ch not in vowels)
        if consonant_count == n:
            result.append(word)
    return result


def get_closest_vowel(word):
    vowels = set('aeiouAEIOU')
    for i in range(len(word) - 2, 0, -1):
        if word[i] in vowels and word[i-1] not in vowels and word[i+1] not in vowels:
            return word[i]
    return ""


def match_parens(lst):
    def check(s):
        depth = 0
        for ch in s:
            if ch == '(':
                depth += 1
            else:
                depth -= 1
            if depth < 0:
                return False
        return depth == 0
    s1, s2 = lst
    if check(s1 + s2) or check(s2 + s1):
        return 'Yes'
    return 'No'


def maximum(arr, k):
    if k == 0:
        return []
    arr = sorted(arr)
    return arr[-k:]


def solution(lst):
    return sum(lst[i] for i in range(0, len(lst), 2) if lst[i] % 2 != 0)


def add_elements(arr, k):
    return sum(x for x in arr[:k] if -100 <= x <= 99)


def get_odd_collatz(n):
    odd_nums = set()
    while n != 1:
        if n % 2 != 0:
            odd_nums.add(n)
        n = n // 2 if n % 2 == 0 else 3 * n + 1
    odd_nums.add(1)
    return sorted(odd_nums)


def valid_date(date):
    if not date:
        return False
    parts = date.split('-')
    if len(parts) != 3:
        return False
    for p in parts:
        if not p.isdigit():
            return False
    month, day, year = int(parts[0]), int(parts[1]), int(parts[2])
    if month < 1 or month > 12:
        return False
    if month in (1, 3, 5, 7, 8, 10, 12):
        if day < 1 or day > 31:
            return False
    elif month in (4, 6, 9, 11):
        if day < 1 or day > 30:
            return False
    else:
        if day < 1 or day > 29:
            return False
    return True


def split_words(txt):
    if ' ' in txt:
        return txt.split()
    elif ',' in txt:
        return txt.split(',')
    else:
        return sum(1 for ch in txt if ch.islower() and (ord(ch) - ord('a')) % 2 == 1)


def is_sorted(lst):
    for i in range(len(lst) - 1):
        if lst[i] > lst[i + 1]:
            return False
    from collections import Counter
    counts = Counter(lst)
    for v in counts.values():
        if v > 2:
            return False
    return True


def intersection(interval1, interval2):
    start = max(interval1[0], interval2[0])
    end = min(interval1[1], interval2[1])
    if start > end:
        return "NO"
    length = end - start
    if length < 2:
        return "NO"
    for i in range(2, int(length**0.5) + 1):
        if length % i == 0:
            return "NO"
    return "YES"


def prod_signs(arr):
    if not arr:
        return None
    product = 1
    total = 0
    for x in arr:
        if x > 0:
            product *= 1
        elif x < 0:
            product *= -1
        else:
            product = 0
        total += abs(x)
    return total * product


def minPath(grid, k):
    N = len(grid)
    # Find the minimum value cell
    min_val = float('inf')
    min_pos = (0, 0)
    for i in range(N):
        for j in range(N):
            if grid[i][j] < min_val:
                min_val = grid[i][j]
                min_pos = (i, j)

    # BFS/DFS to find lexicographically smallest path of length k
    # Use priority queue approach
    import heapq
    # State: (path_tuple, row, col, length)
    heap = [(min_val, min_pos[0], min_pos[1], 1, [min_val])]
    # Actually let's use a different approach - BFS with path tracking
    # Since k can be large, we use the fact that we can revisit cells
    # The optimal strategy: find the minimum value cell, then oscillate with its smallest neighbor

    if k == 1:
        return [min_val]

    # Find neighbors of min_pos
    r, c = min_pos
    neighbors = []
    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < N and 0 <= nc < N:
            neighbors.append(grid[nr][nc])
    min_neighbor = min(neighbors)

    # The optimal path starts at min_val, then oscillates between min_val and min_neighbor
    result = []
    for i in range(k):
        if i % 2 == 0:
            result.append(min_val)
        else:
            result.append(min_neighbor)
    return result


def tri(n):
    result = [1]
    if n >= 1:
        result.append(3)
    for i in range(2, n + 1):
        if i % 2 == 0:
            result.append(1 + i // 2)
        else:
            result.append(result[-1] + result[-2] + (1 + (i + 1) // 2))
    return result


def digits(n):
    product = 1
    found = False
    for d in str(n):
        if int(d) % 2 != 0:
            product *= int(d)
            found = True
    return product if found else 0


def is_nested(string):
    opening_bracket_index = []
    closing_bracket_index = []
    for i in range(len(string)):
        if string[i] == '[':
            opening_bracket_index.append(i)
        else:
            closing_bracket_index.append(i)
    closing_bracket_index.reverse()
    cnt = 0
    i = 0
    l = len(closing_bracket_index)
    for idx in opening_bracket_index:
        if i < l and idx < closing_bracket_index[i]:
            cnt += 1
            i += 1
    return cnt >= 2


def sum_squares(lst):
    import math
    return sum(math.ceil(x) ** 2 for x in lst)


def check_if_last_char_is_a_letter(txt):
    if not txt:
        return False
    if txt[-1].isalpha():
        if len(txt) == 1:
            return True
        if txt[-2] == ' ':
            return True
    return False


def can_arrange(arr):
    for i in range(len(arr) - 1, 0, -1):
        if arr[i] < arr[i - 1]:
            return i
    return -1


def largest_smallest_integers(lst):
    negatives = [x for x in lst if x < 0]
    positives = [x for x in lst if x > 0]
    a = max(negatives) if negatives else None
    b = min(positives) if positives else None
    return (a, b)


def compare_one(a, b):
    def to_float(x):
        if isinstance(x, str):
            return float(x.replace(',', '.'))
        return float(x)
    fa, fb = to_float(a), to_float(b)
    if fa > fb:
        return a
    elif fb > fa:
        return b
    return None


def is_equal_to_sum_even(n):
    return n % 2 == 0 and n >= 8


def special_factorial(n):
    result = 1
    fact = 1
    for i in range(1, n + 1):
        fact *= i
        result *= fact
    return result


def fix_spaces(text):
    result = []
    i = 0
    while i < len(text):
        if text[i] == ' ':
            count = 0
            while i < len(text) and text[i] == ' ':
                count += 1
                i += 1
            if count > 2:
                result.append('-')
            else:
                result.append('_' * count)
        else:
            result.append(text[i])
            i += 1
    return ''.join(result)


def file_name_check(file_name):
    if file_name.count('.') != 1:
        return 'No'
    parts = file_name.split('.')
    name, ext = parts[0], parts[1]
    if not name:
        return 'No'
    if not name[0].isalpha():
        return 'No'
    if ext not in ('txt', 'exe', 'dll'):
        return 'No'
    digit_count = sum(1 for ch in file_name if ch.isdigit())
    if digit_count > 3:
        return 'No'
    return 'Yes'


def sum_squares(lst):
    total = 0
    for i, x in enumerate(lst):
        if i % 3 == 0:
            total += x ** 2
        elif i % 4 == 0:
            total += x ** 3
        else:
            total += x
    return total


def words_in_sentence(sentence):
    def is_prime(n):
        if n < 2:
            return False
        for i in range(2, int(n**0.5) + 1):
            if n % i == 0:
                return False
        return True
    words = sentence.split()
    return ' '.join(w for w in words if is_prime(len(w)))


def simplify(x, n):
    from fractions import Fraction
    fx = Fraction(x)
    fn = Fraction(n)
    product = fx * fn
    return product.denominator == 1


def order_by_points(nums):
    def digits_sum(n):
        neg = 1
        if n < 0:
            n, neg = -1 * n, -1
        n = [int(i) for i in str(n)]
        n[0] = n[0] * neg
        return sum(n)
    return sorted(nums, key=digits_sum)


def specialFilter(nums):
    count = 0
    for n in nums:
        if n > 10:
            first = int(str(n)[0])
            last = n % 10
            if first % 2 != 0 and last % 2 != 0:
                count += 1
    return count


def get_max_triples(n):
    a = [i * i - i + 1 for i in range(1, n + 1)]
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                if (a[i] + a[j] + a[k]) % 3 == 0:
                    count += 1
    return count


def bf(planet1, planet2):
    planets = ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]
    if planet1 not in planets or planet2 not in planets:
        return ()
    i1 = planets.index(planet1)
    i2 = planets.index(planet2)
    if i1 > i2:
        i1, i2 = i2, i1
    return tuple(planets[i1 + 1:i2])


def sorted_list_sum(lst):
    lst = [w for w in lst if len(w) % 2 == 0]
    lst.sort(key=lambda w: (len(w), w))
    return lst


def x_or_y(n, x, y):
    def is_prime(num):
        if num < 2:
            return False
        for i in range(2, int(num**0.5) + 1):
            if num % i == 0:
                return False
        return True
    return x if is_prime(n) else y


def double_the_difference(lst):
    return sum(x ** 2 for x in lst if isinstance(x, int) and x > 0 and x % 2 != 0)


def compare(game, guess):
    return [abs(g - s) for g, s in zip(guess, game)]


def Strongest_Extension(class_name, extensions):
    def strength(ext):
        cap = sum(1 for c in ext if c.isupper())
        sm = sum(1 for c in ext if c.islower())
        return cap - sm
    strongest = max(extensions, key=strength)
    return f"{class_name}.{strongest}"


def cycpattern_check(a, b):
    if len(b) > len(a):
        return False
    for i in range(len(b)):
        rotated = b[i:] + b[:i]
        if rotated in a:
            return True
    return False


def even_odd_count(num):
    even_count = 0
    odd_count = 0
    for d in str(abs(num)):
        if int(d) % 2 == 0:
            even_count += 1
        else:
            odd_count += 1
    return (even_count, odd_count)


def int_to_mini_roman(number):
    val = [1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1]
    syms = ['m', 'cm', 'd', 'cd', 'c', 'xc', 'l', 'xl', 'x', 'ix', 'v', 'iv', 'i']
    result = ''
    for i in range(len(val)):
        while number >= val[i]:
            result += syms[i]
            number -= val[i]
    return result


def right_angle_triangle(a, b, c):
    sides = sorted([a, b, c])
    return abs(sides[0]**2 + sides[1]**2 - sides[2]**2) < 1e-7


def find_max(words):
    return min(words, key=lambda w: (-len(set(w)), w))


def eat(number, need, remaining):
    if need <= remaining:
        return [number + need, remaining - need]
    return [number + remaining, 0]


def do_algebra(operator, operand):
    expression = str(operand[0])
    for op, num in zip(operator, operand[1:]):
        expression += op + str(num)
    return eval(expression)


def solve(s):
    has_letter = any(c.isalpha() for c in s)
    if not has_letter:
        return s[::-1]
    return ''.join(c.swapcase() if c.isalpha() else c for c in s)


def string_to_md5(text):
    import hashlib
    if not text:
        return None
    return hashlib.md5(text.encode()).hexdigest()


def generate_integers(a, b):
    lower = max(2, min(a, b))
    upper = min(8, max(a, b))
    return [i for i in range(lower, upper + 1) if i % 2 == 0]

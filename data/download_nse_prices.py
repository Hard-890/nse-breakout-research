"""Download free public TejHQ NSE adjusted-price Parquet files. No API key.
Run: python download_nse_prices.py --start 2010 --end 2025
Defaults: 2018 through 2025.
"""
import argparse
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
import shutil

ROOT = 'https://huggingface.co/datasets/tejhq/indian-markets/resolve/main/prices_adjusted'

def valid_parquet(path):
    if not path.is_file() or path.stat().st_size < 12:
        return False
    with path.open('rb') as f:
        first = f.read(4)
        f.seek(-4, 2)
        return first == b'PAR1' and f.read(4) == b'PAR1'

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start', type=int, default=2018)
    p.add_argument('--end', type=int, default=2025)
    p.add_argument('--output', type=Path, default=Path('stage2_data'))
    args = p.parse_args()
    if not 2010 <= args.start <= args.end <= 2026:
        p.error('Select years between 2010 and 2026, in ascending order.')
    args.output.mkdir(parents=True, exist_ok=True)
    for year in range(args.start, args.end+1):
        dest = args.output / f'nse_{year}.parquet'
        if valid_parquet(dest):
            print(f'Already downloaded: {dest.name}')
            continue
        tmp = dest.with_suffix('.part')
        url = f'{ROOT}/{dest.name}?download=true'
        try:
            print(f'Downloading {year}...', flush=True)
            req = Request(url, headers={'User-Agent':'Stage2PersonalResearch/1.0'})
            with urlopen(req, timeout=120) as response, tmp.open('wb') as out:
                shutil.copyfileobj(response, out)
            if not valid_parquet(tmp):
                raise ValueError('Response is not a complete Parquet file')
            tmp.replace(dest)
            print(f'  Saved {dest.name}: {dest.stat().st_size/1e6:.1f} MB')
        except (HTTPError, URLError, OSError, ValueError) as err:
            tmp.unlink(missing_ok=True)
            raise SystemExit(f'Download stopped at {year}: {err}. Run again to resume.')
    print(f'Finished. Files are in {args.output.resolve()}')
    print('No API key, paid API endpoints, or subscription used.')

if __name__ == '__main__':
    main()

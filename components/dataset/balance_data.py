from utils.io import load_jsonl, write_jsonl

if __name__ == '__main__':
    min_len = 1164

    ablf = load_jsonl('/home/namdp/intent_cls/data/train/account_banned_login_failed.jsonl')[:min_len]
    awt = load_jsonl('/home/namdp/intent_cls/data/train/ask_work_time.jsonl')[:min_len]
    etj = load_jsonl('/home/namdp/intent_cls/data/train/err_transaction.jsonl')[:min_len]
    lge = load_jsonl('/home/namdp/intent_cls/data/train/login_game_error.jsonl')[:min_len]
    rrp = load_jsonl('/home/namdp/intent_cls/data/train/request_reset_password.jsonl')[:min_len]
    uai = load_jsonl('/home/namdp/intent_cls/data/train/update_account_info.jsonl')[:min_len]
    other = load_jsonl('/home/namdp/intent_cls/data/train/other.jsonl')[:min_len]

    train = []

    for account, ask, err, login, request, update, oth in zip(ablf, awt, etj, lge, rrp, uai, other):
        train.append(account)
        train.append(ask)
        train.append(err)
        train.append(login)
        train.append(request)
        train.append(update)
        train.append(oth)

    print(len(train))

    print(train[:7])

    write_jsonl('data/train/data.jsonl', data=train)

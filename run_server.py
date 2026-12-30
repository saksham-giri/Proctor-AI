"""
Runs the Invigilo exam platform at http://localhost:8000.

    python run_server.py --demo                              # first run, with example accounts and an exam
    python run_server.py --create-admin you@example.com      # first run, with your own admin account
    python run_server.py                                     # afterwards
"""
import argparse
import getpass
import os
import sys
import time
from pathlib import Path

from invigilo.db import Database

DEMO_PASSWORD = 'invigilo-demo'
DEMO_USERS = [('admin@demo.local', 'Asha Admin', 'admin'), ('proctor@demo.local', 'Priya Proctor', 'proctor'),
              ('student1@demo.local', 'Sam Student', 'candidate'), ('student2@demo.local', 'Tara Student', 'candidate')]


def add_demo(db):
    from invigilo.app import create_user
    if db.one('SELECT id FROM users'):
        print('The database already has accounts, so the demo data was not added.')
        return
    ids = [create_user(db, email, name, role, DEMO_PASSWORD) for email, name, role in DEMO_USERS]
    exam, _ = db.run('INSERT INTO exams (title, instructions, duration_min, published, created_at) '
                     'VALUES (?, ?, 15, 1, ?)', 'Computer networks: practice test',
                     'Answer all four questions. You can change your answers until you submit.', time.time())
    questions = [
        ('choice', 'Which layer of the OSI model does IP belong to?',
         '["Data link", "Network", "Transport", "Application"]', 1, 1),
        ('choice', 'Which protocol turns domain names into IP addresses?', '["DHCP", "ARP", "DNS", "FTP"]', 2, 1),
        ('choice', 'How many bits are in an IPv6 address?', '["32", "64", "128", "256"]', 2, 1),
        ('text', 'Explain how TCP sets up a connection, and why it needs three messages.', '[]', None, 5)]
    for i, question in enumerate(questions):
        db.run('INSERT INTO questions (exam_id, position, kind, prompt, options, correct, points) '
               'VALUES (?, ?, ?, ?, ?, ?, ?)', exam, i, *question)
    for user in ids[2:]:
        db.run('INSERT INTO enrolments VALUES (?, ?)', exam, user)
    print(f'Demo accounts, all with the password {DEMO_PASSWORD}:')
    for email, _, role in DEMO_USERS:
        print(f'  {role:<10} {email}')


def add_admin(db, email):
    from invigilo.app import create_user
    if db.one('SELECT id FROM users WHERE email = ?', email.lower()):
        sys.exit(f'There is already an account for {email}')
    name = input('Name: ').strip() or email
    password = getpass.getpass('Password (at least 8 characters): ')
    if len(password) < 8:
        sys.exit('The password is too short')
    create_user(db, email, name, 'admin', password)


def main():
    parser = argparse.ArgumentParser(description='Run the Invigilo exam platform.')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--data', default='invigilo_data', help='where the database and evidence are kept')
    parser.add_argument('--demo', action='store_true', help='add example accounts and an exam to a new database')
    parser.add_argument('--create-admin', metavar='EMAIL', help='add an admin account')
    args = parser.parse_args()

    data = Path(args.data).resolve()
    os.chdir(Path(__file__).parent)     # the models are loaded relative to the project folder
    data.mkdir(parents=True, exist_ok=True)
    print('Loading the detection models, which takes up to 30 seconds...')
    import uvicorn
    from invigilo.app import create_app
    from invigilo.vision import Vision

    db = Database(data / 'invigilo.db')
    if args.create_admin:
        add_admin(db, args.create_admin)
    if args.demo:
        add_demo(db)
    if not db.one('SELECT id FROM users'):
        sys.exit('There are no accounts yet. Run again with --demo or --create-admin EMAIL.')
    app = create_app(data, Vision())
    print(f'\nInvigilo is running at http://localhost:{args.port}  (Ctrl+C to stop)\n')
    # only reachable from this computer; browsers don't allow the webcam over plain HTTP from others
    uvicorn.run(app, host='127.0.0.1', port=args.port, log_level='warning')


if __name__ == '__main__':
    main()

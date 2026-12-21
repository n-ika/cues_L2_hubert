#!/usr/bin/env python
#-- coding: UTF-8 --

from psychopy import visual, core, event, gui, sound
import random, time, sys, os

##### USER INPUT #####

homedir = "/Users/jessamyns/Documents/korea/per_kor/"
test_stimdir = homedir + "stim/"
test_num_rounds = 4
practice_stimdir = homedir+ "practice_stim/"
practice_num_rounds = 1

##### CATEGORIZATION #####

# stimdir = directory housing .wav files (will use all); rounds = number of rounds (1 round = 1 block); write = write to data file (1)
def forced_choice(stimdir, rounds, write):
    stim = []
    files = os.listdir(stimdir)
    for file in files:
        if file[-4:] == ".wav":
            stim.append(file)
    i = 1
    choice = "NA"
    while i <= rounds:
        if stimdir != practice_stimdir:
            message.setText(u'세션 ' + str(i) + " / " + str(rounds) + ".")
            message2.setText(u'키보드를누르면시작합니다')
            win.flip()
            event.waitKeys()
        flag = 0
        count = 1
        random.shuffle(stim)
        for word in stim:
            if flag == 1:
                flag = 0
                break
            message.setText(u'지금  __를  누르세요' )
            if stimdir == practice_stimdir:
                message2.setText(str(count) + "/" + str(len(stim)))
            else:
                message2.setText(u'세션 ' + str(i) + "/" + str(rounds) + "  --  " + str(count) + "/" + str(len(stim)))
            win.flip()
            wav = sound.Sound(value=stimdir+word, sampleRate=44100)
            wav.play()
            allKeys = event.waitKeys(keyList=['q','v','p','1','escape'])
            for key in allKeys:
                if key =='q':
                    choice="len"
                elif key=="v":
                    choice="asp"
                elif key == "p":
                    choice="for"
                elif key=="1":
                    flag = 1
                elif key=="escape":
                    core.quit()
                parts = word.split('_')
                vot = parts[1]
                f0 = parts[2]
                closure = (parts[3])[:-4]
                if write == 1:
                    dataFile_cat.write(expInfo['Participant'] + '\t' + word+'\t'+vot+'\t'+f0+'\t'+closure+'\t'+choice+'\n')
                core.wait(0.5)
                count += 1
        if i < rounds and stimdir != practice_stimdir:
            message.setText(u'세션 ' + str(i) + u'이끝났습니다.')
            message2.setText(u'아무버튼을누르면다음순서로진행합니다.')
            win.flip()
            event.waitKeys()
        i += 1

# set up user info
expInfo = {'Participant':'100'}
dateStr = time.strftime("%b_%d_%H%M", time.localtime())
dlg = gui.DlgFromDict(dictionary=expInfo, title='The Experiment', fixed=[dateStr])
if dlg.OK:
    print dateStr
    clock = core.Clock()
else:
    core.quit()

# set up data output file
fileName = expInfo['Participant']+dateStr
dataFile_cat = open('results/'+fileName+'.txt', 'w')
dataFile_cat.write('sub\tfile\tvot\tf0\tclosure\tchoice\n')

# set up window, give instructions
win = visual.Window(fullscr=True, color = 1)
#instructions = visual.ImageStim(win, image="instructions.jpg")
#instructions.draw(win)
#win.flip()
#event.waitKeys()
message = visual.TextStim(win, wrapWidth=1.3, height=0.1, color=-1)
message.setAutoDraw(True)
message2 = visual.TextStim(win, pos=(0,-.2), wrapWidth=1.3, height=0.1, color=-1)
message2.setAutoDraw(True)

message.setText("You will hear syllables inside a sentence:\n" + u'지금  __를  누르세요' + ".\n\nPlease listen to each sentence and decide which syllable you hear (" + u'부, 푸, 뿌' +").\n\nPress any key to begin.")
message2.setText("")
win.flip()
event.waitKeys()

# practice round
message.setText(u'연습')
message2.setText(u'키보드를누르면시작합니다.')
win.flip()
event.waitKeys()

forced_choice(practice_stimdir, practice_num_rounds, 0)

#message.setText("That was the end of the practice round.")
#message2.setText("Press any key to go on to the main experiment.")
message.setText(u'아무버튼을누르면 실험 로진행합니다')
message2.setText(u'')
win.flip()
event.waitKeys()

# test round
forced_choice(test_stimdir, test_num_rounds, 1)

# goodbye
message.setText(u'실험이 끝났습니다.')
message2.setText(u'참여해주셔서 감사합니다!')
win.flip()
event.waitKeys()
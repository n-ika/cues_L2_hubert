#!/usr/bin/env python
#-- coding: UTF-8 --

from psychopy import visual, core, event, gui, sound
import random, time, sys, os

##### USER INPUT #####

homedir = "/Users/jessamyns/Documents/experiments/korea/per_eng/"
test_stimdir = homedir + "stim/"
test_num_rounds = 4
practice_stimdir = homedir+ "practice_stim/"
practice_num_rounds = 1

######################

##### CATEGORIZATION #####

# stimdir = directory housing .wav files (will use all); rounds = number of rounds (1 round = 1 block); write = write to data file (1)
def forced_choice(stimdir, rounds, write):
    stim = []
    files = os.listdir(stimdir)
    for file in files:
        if file[-4:] == ".wav":
            stim.append(file)
    files = os.listdir(practice_stimdir)
    i = 1
    choice = "NA"
    while i <= rounds:
        if stimdir != practice_stimdir:
            message.setText("Block " + str(i) + " of " + str(rounds) + ".")
            message2.setText("Press any key to begin")
            win.flip()
            event.waitKeys()
        flag = 0
        count = 1
        random.shuffle(stim)
        for word in stim:
            if flag == 1:
                flag = 0
                break
            message.setText("I say __.")
            message2.setText("Block " + str(i) + " of " + str(rounds) + "  /  Trial " + str(count) + " of " + str(len(stim)))
            win.flip()
            wav = sound.Sound(value=stimdir+word, sampleRate=44100)
            wav.play()
            allKeys = event.waitKeys(keyList=['p','b','1','escape'])
            for key in allKeys:
                if key =='p':
                    choice="1"
                elif key=="b":
                    choice="0"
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
            message.setText("That's the end of Block " + str(i) + ".")
            message2.setText("Press any key to go on to the next block.")
            win.flip()
            event.waitKeys()
        i += 1

# set up user info
expInfo = {'Participant':'000'}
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
instructions = visual.ImageStim(win, image="instructions.jpg")
instructions.draw(win)
win.flip()
event.waitKeys()
message = visual.TextStim(win, wrapWidth=1.3, height=0.1, color=-1)
message.setAutoDraw(True)
message2 = visual.TextStim(win, pos=(0,-.2), wrapWidth=1.3, height=0.1, color=-1)
message2.setAutoDraw(True)

# practice round
message.setText("Practice Round")
message2.setText("Press any key to begin")
win.flip()
event.waitKeys()

forced_choice(practice_stimdir, practice_num_rounds, 0)

message.setText("That was the end of the practice round.")
message2.setText("Press any key to go on to the main experiment.")
win.flip()
event.waitKeys()

# test round
forced_choice(test_stimdir, test_num_rounds, 1)

# goodbye
message.setText("That's all - Thank you!")
message2.setText("")
win.flip()
event.waitKeys()
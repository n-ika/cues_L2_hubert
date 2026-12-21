#!/usr/bin/env python
#-- coding: UTF-8 --

### Presents a practice and test wordlist for presentation for reading aloud. 
### Can be set to advance independently at a steady rate or wait for user input. 
### Default is three reps of the wordlist. 

from psychopy import visual, core, event, gui
import random, time, codecs

##### USER INPUT #####


test_words = {
u'개':"0ke0",
u'캐':"khe0",
u'깨':"kke0",
u'곰':"0kom",
u'골':"0kol",
u'코':"kho0",
u'콩':"khoN",
u'꼰':"kkon",
u'꼴':"kkol",
u'검':"0kcm",
u'컵':"khcp",
u'껌':"kkcm",
u'국':"0kuk",
u'쿵':"khuN",
u'꿈':"kkum",
u'발':"0pal",
u'팔':"phal",
u'빵':"ppaN",
u'비':"0pi0",
u'핀':"phin",
u'삠':"ppim",
u'불':"0pul",
u'풀':"phul",
u'뿔':"ppul",
u'달':"0tal",
u'당':"0taN",
u'탈':"thal",
u'탕':"thaN",
u'딸':"ttal",
u'땅':"ttaN",
u'댐':"0tem",
u'테':"the0",
u'때':"tte0",
u'덕':"0tck",
u'턱':"thck",
u'떡':"ttck",
u'득':"0tvk",
u'틀':"thvl",
u'뜻':"ttvS",
u'멍':"mmcN",
u'멍':"mmcN",
u'말':"mmal",
u'밀':"mmil",
u'물':"mmul",
u'날':"nnal",
u'남':"nnam",
u'늪':"nnap",
u'눈':"nnun"
}

practice_words = [u'물', u'떡', u'말', u'눈']

########################################

# Present a given list of stimuli a given number of times (reps) and either write (1) or not to data file.
def present(stimuli, reps, write):
    message2.setText("")
    for a in [practice_words, stimuli.keys(), stimuli.keys(), stimuli.keys()]:
        random.shuffle(a, random.random)
        for word in a:
            time = str(clock.getTime())
#            message.setText("I say '" + word + "'.")
            if stimuli[word][-1] == "0":
                message.setText(u'이거 ' + word + u'예요' + ".")
            else:
                message.setText(u'이거 ' + word +u'이에요' + ".")
            message.draw()
            win.flip()
            stim = stimuli[word]
            if stim[0] in ["m","n"]:
                c1 = stim[1]
                type = "nas"
            elif stim[0] == "0":
                c1 = stim[1]
                type = "len"
            else:
                c1 = stim[0]
                if stim[1] == "h":
                    type = "asp"
                else:
                    type = "for"
            v = stim[2]
            c2 = stim[3]
            if write == 1:
                dataFile.write(stimuli[word]+'\t' + c1 + '\t' + v + '\t' + c2 + '\t' + type + '\t' + time + '\n')
            #event.waitKeys()
            core.wait(3)
            message.setText("")
            message.draw()
            win.flip()
            core.wait(0.25)
            keys = []
            keys = event.getKeys(keyList=['escape'], timeStamped=False)
            if len(keys)>0:
                core.quit()

##### EXPERIMENT #####
expInfo = {'Participant':'00'}
dateStr = time.strftime("%b_%d_%H%M", time.localtime())
dlg = gui.DlgFromDict(dictionary=expInfo, title='The Experiment', fixed=[dateStr])
if dlg.OK:
    print dateStr
    clock = core.Clock()
else:
    core.quit()

#create text file to save data
fileName = expInfo['Participant'] + dateStr
dataFile = open(fileName+'.txt', 'w')
dataFile.write('word\tc1\tv\tc2\ttype\ttime\n')
        
#Create window, give instructions
win = visual.Window(fullscr=True, color=1)
mouse = event.Mouse()
message = visual.TextStim(win, pos=(0,.2), wrapWidth=1.3, height=0.1, color=-1)
message2 = visual.TextStim(win, pos=(0, -.1), wrapWidth=1.3, height=0.1, color=-1)
message.setAutoDraw(True)
message2.setAutoDraw(True)
event.waitKeys()
#message.setText("Please read the sentences on the screen.")
message.setText(u'모니터에 나타나는 문장들을 읽으세요.')
message2.setText("")
#message2.setText("Practice Round: Press any key to begin")
#win.flip()
#event.waitKeys()

#present(practice_words, 1, 0)
#message.setText("That was the end of the practice round.\nPlease ask if you have any questions.")
#message2.setText("Otherwise, press any key to begin the full experiment.")
win.flip()
event.waitKeys()
present(test_words, 3, 1)
#message.setText("That's the end - Thanks for participating!")
message2.setText("")
message.setText(u'실험이 끝났습니다.' + "\n\n" + u'참여해주셔서 감사합니다!')
win.flip()
event.waitKeys()